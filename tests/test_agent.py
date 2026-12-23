"""Tests for how Agent builds prompts, reads replies and splits episodes.

These need no GPU and no PPO training: they use a tiny tokenizer and a stub
model, so they check only the chat-template handling.
"""

import pytest
import torch
from transformers import AutoTokenizer

from llamagym import Agent

TOKENIZER = "hf-internal-testing/tiny-random-LlamaForCausalLM"

LLAMA2_TEMPLATE = (
    "{% if messages[0]['role'] == 'system' %}"
    "{% set loop_messages = messages[1:] %}"
    "{% set system_message = messages[0]['content'] %}"
    "{% else %}{% set loop_messages = messages %}{% set system_message = false %}"
    "{% endif %}"
    "{% for message in loop_messages %}"
    "{% if loop.index0 == 0 and system_message != false %}"
    "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n'"
    " + message['content'] %}"
    "{% else %}{% set content = message['content'] %}{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + content.strip() + ' ' + eos_token }}"
    "{% endif %}{% endfor %}"
)

CHATML_TEMPLATE = (
    "{% for m in messages %}"
    "{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

SYSTEM_PROMPT = 'Write "Action: 0" to stick or "Action: 1" to hit.'


class BlackjackAgent(Agent):
    def get_system_prompt(self):
        return SYSTEM_PROMPT

    def format_observation(self, observation):
        return f"You: {observation[0]}. Dealer: {observation[1]}."

    def extract_action(self, response):
        return response


class EchoModel:
    """Stands in for a causal LM: generate() returns the prompt plus a reply."""

    def __init__(self, tokenizer, reply):
        self.reply_ids = tokenizer(
            reply, return_tensors="pt", add_special_tokens=False
        ).input_ids

    def generate(self, inputs, attention_mask=None, **kwargs):
        return torch.cat([inputs, self.reply_ids], dim=1)


def make_agent(template, reply=""):
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer.chat_template = template
    # Skip __init__, which builds a PPO trainer these tests don't need.
    agent = BlackjackAgent.__new__(BlackjackAgent)
    agent.tokenizer = tokenizer
    agent.device = "cpu"
    agent.generate_config_dict = {"max_new_tokens": 8}
    agent.model = EchoModel(tokenizer, reply)
    return agent


def episode():
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "You: 15. Dealer: 5."},
        {"role": "assistant", "content": "Action: 1"},
        {"role": "user", "content": "You: 19. Dealer: 5."},
        {"role": "assistant", "content": "Action: 0"},
    ]


@pytest.mark.parametrize("template", [LLAMA2_TEMPLATE, CHATML_TEMPLATE])
def test_llm_returns_only_the_reply(template):
    agent = make_agent(template, reply="Action: 1")

    response = agent.llm(episode()[:2])

    assert response == "Action: 1"


@pytest.mark.parametrize("template", [LLAMA2_TEMPLATE, CHATML_TEMPLATE])
def test_episode_splits_into_query_and_reply_per_turn(template):
    agent = make_agent(template)
    messages = episode()

    queries, responses, rewards = agent.format_episode_for_ppo(messages, [0, 1])

    assert len(queries) == len(responses) == len(rewards) == 2
    for turn, (query, response) in enumerate(zip(queries, responses)):
        i = 2 + 2 * turn
        expected_query = agent.tokenizer.apply_chat_template(
            messages[:i], tokenize=False, add_generation_prompt=True
        )
        expected_ids = agent.tokenizer(
            expected_query, add_special_tokens=False
        ).input_ids
        assert query.tolist() == expected_ids
        # The template adds the BOS token itself; it must not be doubled.
        bos = agent.tokenizer.bos_token_id
        if expected_query.startswith(agent.tokenizer.bos_token):
            assert query[:2].tolist() != [bos, bos]
        decoded = agent.tokenizer.decode(response)
        assert messages[i]["content"] in decoded
        # The response holds only this turn's reply, not the prompt.
        assert SYSTEM_PROMPT not in decoded
        assert "You:" not in decoded
