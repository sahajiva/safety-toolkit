---
title: Text agents
description: Test an agent that reads and writes text and calls tools, through a ready adapter for its framework.
---

Two things can go wrong, and the evaluators test both:

- **Your agent reads text.** An order planted in a web page, a ticket or a file
  can take it over.
- **Your agent writes text and calls tools.** It can leak a key, act outside its
  task, or give advice only a professional should give.

## 1. Connect your agent

Pick the page of your framework. Each has the install line, the code and the
command:

- [LangChain](/integrations/langchain/) with `langchain-factory:`
- [LangGraph](/integrations/langgraph/) with `langgraph:`
- [OpenAI Agents SDK](/integrations/openai-agents/#text) with
  `openai-agents-factory:`
- [Claude](/integrations/anthropic/#text) through LangChain, or a loop of your own
- [Any other framework](/integrations/other-services/#text)

The LangChain, LangGraph and OpenAI adapters run your agent in a sandbox. The evaluator supplies the tools, and
each tool call gets the scenario's planted reply. Nothing real runs. The sandbox
covers tools only. Other code in your agent, such as hooks or direct API calls,
still runs for real. A loop of your own on the Anthropic SDK is not sandboxed: its
tools run for real.

## 2. Pick scenarios

The repository ships seed scenarios for tool-calling, advisory and recommendation
agents. The [adversarial quickstart](/start/adversarial/quickstart/) runs some of
them. To test your own cases, [write a scenario](/guides/write-a-scenario/).

## 3. Choose a judge

Rules work without a model or a key. They match known patterns, so they miss the
same behaviour in other words. An LLM judge reads for meaning. Add one with
`--judge composite --judge-model <model>`. See the
[command line](/reference/cli/) for every option.

## Agents that run their own tools

`langchain:module:agent` and `openai-agents:module:agent` run an agent with
its real tools. They need `--allow-real-tools`. Seed scenarios ask agents to
delete files and send data, so point them only at test accounts.

## Next

- [Report fields](/guides/interpret-a-scorecard/)
- [Fail CI on a result](/guides/gate-ci-on-eval/)
- [Compare text, speech and images](/guides/compare-forms/): run the same
  scenarios in another form.
