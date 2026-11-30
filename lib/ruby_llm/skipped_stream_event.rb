# frozen_string_literal: true

module RubyLLM
  SkippedStreamEvent = Struct.new(:provider, :model, :site, :event_type, :byte_size, :error_class,
                                  keyword_init: true) do
    # Returns the event's fields as <tt>key=value</tt> pairs joined by
    # spaces, with +nil+ written as <tt>-</tt>.
    def log_fields
      to_h.map { |key, value| "#{key}=#{value.nil? ? '-' : value}" }.join(' ')
    end
  end

  # A stream event a parser could not decode and dropped. Each one is logged
  # at warn and passed to +config.on_stream_parse_error+. The payload itself
  # is never kept, only its size.
  #
  #   RubyLLM.configure do |config|
  #     config.on_stream_parse_error = ->(event) { Rails.logger.info(event.to_h) }
  #   end
  #
  # Fields: +provider+ (provider slug), +model+ (model id), +site+ (one of
  # SITES), +event_type+ (the SSE +event:+ name or Bedrock +:event-type+
  # header, or +nil+), +byte_size+ (size of the dropped payload), and
  # +error_class+ (the decoding error's class name, or +nil+ when the payload
  # decoded but was not a JSON object).
  class SkippedStreamEvent
    SITES = %i[sse_data event_payload event_type_header exception_type_header content_block_delta].freeze

    # Logs +event+ at warn and passes it to <tt>config.on_stream_parse_error</tt>.
    # An exception from the hook is logged and never ends the stream.
    def self.report(event, config)
      RubyLLM.logger.warn("RubyLLM skipped a stream event it could not parse: #{event.log_fields}")
      hook = config&.on_stream_parse_error
      return unless hook

      begin
        hook.call(event)
      rescue StandardError => e
        RubyLLM.logger.warn("RubyLLM on_stream_parse_error hook raised #{e.class}: #{e.message}")
      end
    end

    module Reporting # :nodoc:
      private

      def skip_stream_event(site, payload, event_type: nil, error: nil)
        event = SkippedStreamEvent.new(
          provider: @provider&.slug,
          model: @model&.id,
          site: site,
          event_type: event_type,
          byte_size: payload.to_s.bytesize,
          error_class: error&.class&.name
        ).freeze
        @stream_accumulator&.skip_event
        SkippedStreamEvent.report(event, @config || RubyLLM.config)
        nil
      end
    end
  end
end
