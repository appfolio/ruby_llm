# frozen_string_literal: true

require 'spec_helper'

RSpec.describe RubyLLM::SkippedStreamEvent do
  let(:event) do
    described_class.new(provider: 'bedrock', model: 'us.anthropic.claude-opus-5-5', site: :event_payload,
                        event_type: 'chunk', byte_size: 12, error_class: nil).freeze
  end
  let(:config) { RubyLLM::Configuration.new }

  before { allow(RubyLLM.logger).to receive(:warn) }

  it 'is configured through on_stream_parse_error, nil by default' do
    expect(config.on_stream_parse_error).to be_nil

    hook = ->(_event) {}
    RubyLLM.configure { |c| c.on_stream_parse_error = hook }

    expect(RubyLLM.config.on_stream_parse_error).to be(hook)
  ensure
    RubyLLM.configure { |c| c.on_stream_parse_error = nil }
  end

  it 'lists the sites a parser reports from' do
    expect(described_class::SITES)
      .to eq(%i[sse_data event_payload event_type_header exception_type_header content_block_delta])
  end

  it 'logs the fields at warn, writing nil as a dash' do
    described_class.report(event, config)

    expect(RubyLLM.logger).to have_received(:warn).with(
      'RubyLLM skipped a stream event it could not parse: provider=bedrock ' \
      'model=us.anthropic.claude-opus-5-5 site=event_payload event_type=chunk byte_size=12 error_class=-'
    )
  end

  it 'passes the event to the hook' do
    received = []
    config.on_stream_parse_error = ->(skipped) { received << skipped }

    described_class.report(event, config)

    expect(received).to eq([event])
  end

  it 'logs an exception the hook raises instead of raising it' do
    config.on_stream_parse_error = ->(_event) { raise ArgumentError, 'boom' }

    expect { described_class.report(event, config) }.not_to raise_error
    expect(RubyLLM.logger).to have_received(:warn).with('RubyLLM on_stream_parse_error hook raised ArgumentError: boom')
  end

  it 'counts zero skipped events on a message by default' do
    expect(RubyLLM::Message.new(role: :assistant, content: 'Hi').skipped_stream_events).to eq(0)
  end
end
