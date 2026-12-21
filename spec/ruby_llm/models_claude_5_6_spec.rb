# frozen_string_literal: true

require 'spec_helper'

RSpec.describe RubyLLM::Models do
  include_context 'with configured RubyLLM'

  # Prices are per million tokens (input/output/cache_read/cache_write), from the
  # Bedrock agreement offer rate cards for Claude Opus 5.6 (offer-c24yh67zxp4hm)
  # and Claude Sonnet 5.6 (offer-fzx3gfvft66rs), read 2026-12-21. These are the
  # US rates, used by us. inference profiles, and match the 5.5 models' rates.
  {
    'us.anthropic.claude-opus-5-6' => { input: 4.4, output: 22, cache_read: 0.22, cache_write: 5.5 },
    'us.anthropic.claude-sonnet-5-6' => { input: 2.2, output: 11, cache_read: 0.11, cache_write: 2.75 }
  }.each do |id, cost|
    it "registers #{id} with the documented effort values, pricing and limits" do
      # Look up by raw id rather than RubyLLM.models.find(id, :bedrock): bedrock
      # lookups renormalize the region prefix to the configured bedrock_region.
      model = RubyLLM.models.all.find { |m| m.id == id }

      expect(model).not_to be_nil
      expect(model.reasoning_option_values('effort')).to eq(%w[low medium high xhigh max])
      expect(model.metadata[:cost]).to eq(cost)
      expect(model.context_window).to eq(1_000_000)
      expect(model.max_output_tokens).to eq(128_000)
    end

    it "resolves #{id} on bedrock when bedrock_region is configured" do
      RubyLLM.config.bedrock_region = 'us-west-2'

      found = RubyLLM.models.find(id, :bedrock)

      expect(found.id).to eq(id)
      expect(found.provider).to eq('bedrock')
      expect(found.input_price_per_million).to eq(cost[:input])
    end
  end
end
