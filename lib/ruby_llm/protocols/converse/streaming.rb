# frozen_string_literal: true

require 'json'

module RubyLLM
  module Protocols
    class Converse
      # Streaming implementation for Bedrock ConverseStream (AWS Event Stream).
      module Streaming
        include EventStream

        ErrorResponse = EventStream::ErrorResponse

        private

        def stream_url
          "/model/#{escape_model_id(@model.id)}/converse-stream"
        end

        def stream_response(payload, additional_headers = {}, &block)
          accumulator = StreamAccumulator.new
          @stream_accumulator = accumulator
          decoder = event_stream_decoder
          thinking_state = {}
          block_state = {}

          response = post_event_stream(stream_url, payload, additional_headers) do |chunk|
            parse_stream_chunk(decoder, chunk, accumulator, thinking_state, block_state, &block)
          end

          message = accumulator.to_message(response)
          apply_streamed_blocks(message, block_state)
          RubyLLM.logger.debug { "Stream completed: #{message.content}" }
          message
        end

        def parse_stream_chunk(decoder, raw_chunk, accumulator, thinking_state, block_state = {})
          handle_non_eventstream_error_chunk(raw_chunk)

          decode_events(decoder, raw_chunk).each do |event|
            chunk = build_chunk(event, thinking_state, block_state)
            next unless chunk

            accumulator.add(chunk)
            yield chunk
          end
        end

        # Rebuilds the reply's block list, keyed by contentBlockIndex, in the shape the sync
        # response returns, and keeps it as ContentBlocks when a reasoning block follows text or
        # toolUse (see Chat#reply_content). Reasoning blocks are the finalized thinking.blocks
        # entries; toolUse input is the accumulator's parsed arguments.
        def apply_streamed_blocks(message, block_state)
          blocks = block_state.keys.sort.filter_map { |index| streamed_block(block_state[index], message) }
          message.content = ContentBlocks.new(blocks) if Chat.thinking_interleaved?(blocks)
        end

        def streamed_block(state, message)
          case state[:kind]
          when :reasoning then state[:block]
          when :text then { 'text' => state[:text] }
          when :tool_use
            tool_call = message.tool_calls&.[](state[:id])
            { 'toolUse' => { 'toolUseId' => state[:id], 'name' => tool_call&.name || state[:name],
                             'input' => tool_call&.arguments || {} } }
          end
        end

        def track_content_block(event, delta, block_state)
          tool_use = event.dig('contentBlockStart', 'start', 'toolUse')
          if tool_use
            block_state[event.dig('contentBlockStart', 'contentBlockIndex')] =
              { kind: :tool_use, id: tool_use['toolUseId'], name: tool_use['name'] }
            return
          end

          index = event.dig('contentBlockDelta', 'contentBlockIndex')
          return unless index && delta['text'].is_a?(String)

          state = (block_state[index] ||= { kind: :text, text: +'' })
          state[:text] << delta['text'] if state[:kind] == :text
        end

        def decode_events(decoder, raw_chunk)
          decode_event_messages(decoder, raw_chunk).filter_map do |message|
            type = event_type_header(message)
            event = decode_event_payload(message.payload.read, event_type: type)
            next unless event

            event = nest_event_under_type(event, type)
            RubyLLM.logger.debug { "Bedrock stream event keys: #{event.keys}" } if RubyLLM.config.log_stream_debug
            event
          end
        end

        # A ConverseStream wire message carries its event type in the eventstream
        # :event-type header (":exception-type" for error events); the JSON payload is the
        # bare member struct — e.g. {"contentBlockIndex":0,"delta":{...}} for a
        # contentBlockDelta, {"stopReason":"tool_use"} for a messageStop. The extractors in
        # this module dig by event name ({'contentBlockDelta' => {...}}), so re-nest the
        # payload under its header type here. A payload already nested under its type (the
        # shape older specs fabricate) or a message with no type header passes through
        # unchanged.
        def nest_event_under_type(event, type)
          return event unless type
          return event if event.key?(type)

          { type => event }
        end

        def build_chunk(event, thinking_state = {}, block_state = {})
          raise_stream_error(event) if stream_error_event?(event)

          delta = normalized_delta(event)
          track_thinking_delta(event, delta, thinking_state)
          track_content_block(event, delta, block_state)
          metadata_usage, usage = event_usage(event)

          Chunk.new(
            role: :assistant,
            model_id: event['modelId'] || @model&.id,
            content: delta['text'],
            thinking: Thinking.build(
              text: extract_thinking_delta(delta),
              signature: extract_thinking_signature(event, delta),
              blocks: extract_finalized_thinking_blocks(event, thinking_state, block_state)
            ),
            tool_calls: extract_tool_calls(event, delta),
            input_tokens: extract_input_tokens(metadata_usage, usage),
            output_tokens: extract_output_tokens(metadata_usage, usage),
            cached_tokens: extract_cached_tokens(metadata_usage, usage),
            cache_creation_tokens: extract_cache_creation_tokens(metadata_usage, usage),
            thinking_tokens: extract_reasoning_tokens(metadata_usage, usage),
            finish_reason: extract_finish_reason(event)
          )
        end

        # Bedrock Converse Stream splits each reasoningContent block across a contentBlockStart
        # and one or more contentBlockDelta events, all sharing a contentBlockIndex, with no
        # signal distinguishing a reasoning block from a text/tool_use block other than the
        # presence of reasoningContent itself. State is created lazily, keyed by index, the
        # first time reasoningContent appears for that index, and finalized into a single raw
        # block — shaped exactly like the blocks Converse::Chat.parse_thinking captures from
        # the non-streaming response — on that index's contentBlockStop
        # (see extract_finalized_thinking_blocks).
        def track_thinking_delta(event, delta, thinking_state)
          index, reasoning_content = thinking_delta_source(event, delta)
          return unless index && reasoning_content.is_a?(Hash)

          state = (thinking_state[index] ||= { text: +'', signature: nil, redacted: nil })
          apply_reasoning_content(state, reasoning_content)
        end

        def apply_reasoning_content(state, reasoning_content)
          reasoning_text = reasoning_content['reasoningText'] || {}

          text = reasoning_text['text'] || reasoning_content['text']
          signature = reasoning_text['signature'] || reasoning_content['signature']
          redacted = reasoning_content['redactedContent']

          state[:text] << text if text.is_a?(String)
          state[:signature] = signature if signature
          state[:redacted] = state[:redacted].to_s + redacted if redacted
        end

        def thinking_delta_source(event, delta)
          start_index = event.dig('contentBlockStart', 'contentBlockIndex')
          return [start_index, event.dig('contentBlockStart', 'start', 'reasoningContent')] if start_index

          delta_index = event.dig('contentBlockDelta', 'contentBlockIndex')
          [delta_index, delta['reasoningContent']]
        end

        # A thinking block finalizes on its own content_block_stop. As a safety net, messageStop
        # (end of the event stream, on ANY stopReason including truncation) also finalizes any
        # block still open at that point IF it is structurally complete (has a signature or
        # redacted-content marker) — Bedrock is not guaranteed to emit a content_block_stop for
        # every index before the stream ends (observed for at least one redacted-thinking block
        # immediately superseded by the next index's content_block_start with no stop in
        # between). Without this net, such a block is dropped from thinking.blocks entirely,
        # silently falling back to format_single_thinking_block's lossy text/signature
        # reconstruction — which Anthropic rejects on replay ("Invalid `data` in
        # `redacted_thinking` block") since a reconstructed single block does not match the raw
        # shape the API originally sent.
        #
        # A block still open with neither a signature nor redacted content (text-only, or fully
        # empty) is genuinely half-formed — e.g. truncated mid-thought before the model ever
        # emitted its closing signature — and stays dropped: Anthropic rejects replay of a
        # thinking block without a valid signature, so a half-formed block is worse than none.
        def extract_finalized_thinking_blocks(event, thinking_state, block_state = {})
          index = event.dig('contentBlockStop', 'contentBlockIndex')
          if index
            state = thinking_state.delete(index)
            return nil unless state

            block = record_reasoning_block(block_state, index, finalize_thinking_block(state))
            return block ? [block] : nil
          end

          return nil unless event.key?('messageStop') && thinking_state.any?

          finalize_remaining_thinking_blocks(thinking_state, block_state)
        end

        def finalize_remaining_thinking_blocks(thinking_state, block_state = {})
          blocks = thinking_state.keys.sort.filter_map do |index|
            state = thinking_state.delete(index)
            next unless state[:redacted] || state[:signature]

            record_reasoning_block(block_state, index, finalize_thinking_block(state))
          end
          blocks.empty? ? nil : blocks
        end

        def record_reasoning_block(block_state, index, block)
          block_state[index] = { kind: :reasoning, block: block } if block
          block
        end

        def finalize_thinking_block(state)
          return { 'reasoningContent' => { 'redactedContent' => state[:redacted] } } if state[:redacted]
          return nil if state[:text].empty? && state[:signature].nil?

          {
            'reasoningContent' => {
              'reasoningText' => { 'text' => state[:text], 'signature' => state[:signature] }.compact
            }
          }
        end

        def extract_finish_reason(event)
          event.dig('messageStop', 'stopReason') || event['stopReason']
        end

        def event_usage(event)
          [
            event.dig('metadata', 'usage') || {},
            event['usage'] || {}
          ]
        end

        def extract_input_tokens(metadata_usage, usage)
          bedrock_usage = metadata_usage['inputTokens'] ? metadata_usage : usage
          Chat.input_tokens(bedrock_usage) if bedrock_usage['inputTokens']
        end

        def extract_output_tokens(metadata_usage, usage)
          metadata_usage['outputTokens'] || usage['outputTokens']
        end

        def extract_cached_tokens(metadata_usage, usage)
          metadata_usage['cacheReadInputTokens'] || usage['cacheReadInputTokens']
        end

        def extract_cache_creation_tokens(metadata_usage, usage)
          metadata_usage['cacheWriteInputTokens'] || usage['cacheWriteInputTokens']
        end

        def extract_reasoning_tokens(metadata_usage, usage)
          Chat.reasoning_tokens(metadata_usage) || Chat.reasoning_tokens(usage)
        end

        def stream_error_event?(event)
          event.keys.any? { |key| key.end_with?('Exception') } || event['type'] == 'error'
        end

        def raise_stream_error(event)
          if event['type'] == 'error'
            message = event.dig('error', 'message') || 'Bedrock streaming error'
            response = ErrorResponse.new({ 'message' => message }, 500)
            ErrorMiddleware.parse_error(provider: self, response: response)
            return
          end

          key = event.keys.find { |candidate| candidate.end_with?('Exception') }
          raise_event_stream_exception(key, event[key]['message'])
        end

        def extract_thinking_delta(delta)
          reasoning_content = delta['reasoningContent'] || {}

          reasoning_text = reasoning_content['reasoningText'] || {}
          reasoning_text['text'] || reasoning_content['text']
        end

        def extract_thinking_signature(event, delta)
          signature = extract_signature_from_delta(delta)
          return signature if signature

          signature = extract_signature_from_start(event)
          return signature if signature

          nil
        end

        def extract_signature_from_delta(delta)
          reasoning_content = delta['reasoningContent'] || {}
          reasoning_text = reasoning_content['reasoningText'] || {}
          reasoning_text['signature'] || reasoning_content['signature']
        end

        def extract_signature_from_start(event)
          start = event.dig('contentBlockStart', 'start', 'reasoningContent')
          return nil unless start

          reasoning_text = start['reasoningText'] || {}
          return reasoning_text['signature'] if reasoning_text['signature']
          return start['redactedContent'] if start['redactedContent']

          nil
        end

        def extract_tool_calls(event, delta)
          return extract_tool_call_start(event) if tool_call_start_event?(event)
          return extract_tool_call_delta(delta) if tool_call_delta_event?(event)

          nil
        end

        def tool_call_start_event?(event)
          event['contentBlockStart'] || event['start']
        end

        def tool_call_delta_event?(event)
          event['contentBlockDelta'] || event.dig('delta', 'toolUse')
        end

        def extract_tool_call_start(event)
          tool_use = event.dig('contentBlockStart', 'start', 'toolUse') || event.dig('start', 'toolUse')
          return nil unless tool_use

          tool_use_id = tool_use['toolUseId']
          {
            tool_use_id => ToolCall.new(
              id: tool_use_id,
              name: tool_use['name'],
              arguments: tool_use['input'] || {}
            )
          }
        end

        def extract_tool_call_delta(delta)
          input = delta.dig('toolUse', 'input')
          return nil unless input

          { nil => ToolCall.new(id: nil, name: nil, arguments: input) }
        end

        # Decoded once per event: a delta sent as a JSON string that fails to parse is reported as
        # one skip, not once per extractor.
        def normalized_delta(event)
          delta = event.dig('contentBlockDelta', 'delta') || event['delta'] || {}
          return delta if delta.is_a?(Hash)

          if delta.is_a?(String) && !delta.empty?
            JSON.parse(delta)
          else
            {}
          end
        rescue JSON::ParserError => e
          skip_stream_event(:content_block_delta, delta, event_type: 'contentBlockDelta', error: e)
          {}
        end
      end
    end
  end
end
