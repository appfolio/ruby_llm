# frozen_string_literal: true

require 'base64'
require 'faraday'
require 'json'

module RubyLLM
  module Protocols
    module Bedrock
      # The AWS eventstream framing Bedrock streams its responses in, shared by
      # every protocol that reads one. The including protocol supplies
      # +stream_url+ and +build_chunk+, which turns one decoded event into a
      # Chunk.
      module EventStream
        include SkippedStreamEvent::Reporting

        ErrorResponse = Struct.new(:body, :status)

        private

        def eventstream_response(payload, additional_headers = {}, &block)
          accumulator = @stream_accumulator = RubyLLM::Protocol::StreamAccumulator.new
          decoder = event_stream_decoder
          body = JSON.generate(payload)
          progress = {}

          faraday_v1 = Faraday::VERSION.start_with?('1')
          on_data = RubyLLM::Protocol::Streaming::FaradayHandlers.build(
            faraday_v1: faraday_v1,
            on_chunk: ->(chunk, _env) { parse_stream_chunk(decoder, chunk, accumulator, progress, &block) },
            on_failed_response: ->(chunk, env) { handle_failed_stream(chunk, env) }
          )

          response = @connection.post(stream_url, payload, usage: @usage_tracker) do |req|
            req.headers.merge!(@provider.sign_headers('POST', stream_url, body))
            req.headers.merge!(additional_headers) unless additional_headers.empty?
            req.headers['Accept'] = 'application/vnd.amazon.eventstream'
            (req.options.context ||= {})[RubyLLM::Transport::Connection::STREAM_PROGRESS_KEY] = progress

            if faraday_v1
              req.options[:on_data] = on_data
            else
              req.options.on_data = on_data
            end
          end

          message = accumulator.to_message(response)
          RubyLLM.logger.debug { "Stream completed: #{message.content}" }
          message
        ensure
          @stream_accumulator = nil
        end

        def event_stream_decoder
          require 'aws-eventstream'
          Aws::EventStream::Decoder.new
        rescue LoadError
          raise Error,
                'The aws-eventstream gem is required for Bedrock streaming. ' \
                'Please add it to your Gemfile: gem "aws-eventstream"'
        end

        # The error body arrives in as many reads as the adapter hands out, so
        # it accumulates on the env, which ErrorMiddleware clears per attempt.
        def handle_failed_stream(chunk, env)
          buffer = failed_stream_buffer(env)
          buffer << chunk
          error_response = env.merge(body: JSON.parse(buffer))
          Transport::ErrorMiddleware.parse_error(provider: self, response: error_response)
        rescue JSON::ParserError
          RubyLLM.logger.debug { "Accumulating Bedrock stream error chunk: #{chunk}" }
        end

        def failed_stream_buffer(env)
          (env[:streaming_state] ||= RubyLLM::Protocol::Streaming::StreamState.new).buffer
        end

        def parse_stream_chunk(decoder, raw_chunk, accumulator, progress)
          handle_non_eventstream_error_chunk(raw_chunk)

          decode_events(decoder, raw_chunk).each do |event|
            chunk = build_chunk(event)
            next unless chunk

            accumulator.add(chunk)
            progress[:started] = true
            yield chunk
          end
        end

        def handle_non_eventstream_error_chunk(raw_chunk)
          text = raw_chunk.to_s

          if text.start_with?('event: error')
            payload = text.lines.find { |line| line.start_with?('data:') }&.delete_prefix('data:')&.strip
            raise_streaming_chunk_error(payload) if payload
            return
          end

          return unless text.lstrip.start_with?('{') && text.include?('"error"')

          raise_streaming_chunk_error(text)
        end

        def raise_streaming_chunk_error(payload)
          parsed = JSON.parse(payload)
          message = parsed.dig('error', 'message') || parsed['message'] || 'Bedrock streaming error'
          response = ErrorResponse.new({ 'message' => message }, 500)
          Transport::ErrorMiddleware.parse_error(provider: self, response: response)
        rescue JSON::ParserError
          nil
        end

        def decode_events(decoder, raw_chunk)
          events = []
          message, eof = decoder.decode_chunk(raw_chunk)

          while message
            event = decode_event(message)
            if event && RubyLLM.config.log_stream_debug
              RubyLLM.logger.debug do
                "Bedrock stream event keys: #{event.keys}"
              end
            end
            events << event if event
            break if eof

            message, eof = decoder.decode_chunk
          end

          events
        end

        # Bedrock delivers modeled errors as a frame after the 200, with the
        # type in the frame headers and a bare message as the payload. Rewrap
        # it under the exception name so raise_stream_error classifies it
        # instead of the frame passing for an empty chunk.
        def decode_event(message)
          return decode_error_frame(message.headers) if stream_error_frame?(message)

          exception_type = stream_exception_type(message)
          payload = message.payload.read
          unless exception_type
            return decode_event_payload(payload, event_type: event_header(message.headers, ':event-type'))
          end

          event = parse_event_payload(payload)
          { exception_type => event.is_a?(Hash) ? event : { 'message' => payload.to_s } }
        rescue JSON::ParserError
          { exception_type => { 'message' => payload.to_s } }
        end

        # Failures the API does not model arrive as an error frame instead,
        # with the code and message in the headers and nothing in the payload.
        def stream_error_frame?(message)
          event_header(message.headers, ':message-type') == 'error'
        end

        def decode_error_frame(headers)
          detail = [event_header(headers, ':error-code'), event_header(headers, ':error-message')].compact.join(': ')
          event = { 'type' => 'error' }
          event['error'] = { 'message' => detail } unless detail.empty?
          event
        end

        def stream_exception_type(message)
          headers = message.headers
          return nil unless event_header(headers, ':message-type') == 'exception'

          event_header(headers, ':exception-type') || 'streamingException'
        end

        def event_header(headers, name)
          header = headers[name]
          header.respond_to?(:value) ? header.value : header
        end

        def decode_event_payload(payload, event_type: nil)
          event = parse_event_payload(payload)
          return event if event.is_a?(Hash)

          skip_stream_event(:event_payload, payload, event_type:)
        rescue JSON::ParserError => e
          skip_stream_event(:event_payload, payload, event_type:, error: e)
        end

        def parse_event_payload(payload)
          outer = JSON.parse(payload)
          return outer unless outer.is_a?(Hash) && outer['bytes'].is_a?(String)

          JSON.parse(Base64.decode64(outer['bytes']))
        end

        def stream_error_event?(event)
          event.keys.any? { |key| key.end_with?('Exception') } || event['type'] == 'error'
        end

        def raise_stream_error(event)
          if event['type'] == 'error'
            message = event.dig('error', 'message') || 'Bedrock streaming error'
            response = ErrorResponse.new({ 'message' => message }, 500)
            Transport::ErrorMiddleware.parse_error(provider: self, response: response)
            return
          end

          key = event.keys.find { |candidate| candidate.end_with?('Exception') }
          payload = event[key]
          message = payload['message'] || key
          status = case key
                   when 'throttlingException' then 429
                   when 'validationException' then 400
                   when 'accessDeniedException', 'unrecognizedClientException' then 401
                   when 'serviceUnavailableException' then 503
                   else 500
                   end

          response = ErrorResponse.new({ 'message' => message }, status)
          Transport::ErrorMiddleware.parse_error(provider: self, response: response)
        end
      end
    end
  end
end
