# frozen_string_literal: true

module RubyLLM
  module Protocols
    class Converse
      # The complete Converse content-block list of a reply whose reasoningContent blocks do not
      # all lead it (e.g. [reasoning, text, reasoning]). Bedrock rejects a latest assistant turn
      # whose thinking blocks moved, so as a Content::Raw the message is sent back
      # block-for-block, in the order received; #text (and #to_s) return the reply's text blocks
      # joined, the same string a plain reply would have as its content.
      class ContentBlocks < RubyLLM::Content::Raw
        def text
          value.filter_map { |block| block['text'] if block['text'].is_a?(String) }.join
        end

        alias to_s text
      end
    end
  end
end
