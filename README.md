# A Rule We Never Sent Appears in Model Replies That Violate Our Instructions

Matteo Leonesi, Francesco Belardinelli, Flavio Corradini

## Abstract

We show how some AI agents built around large language models (LLMs) accessed via API violate an explicit rule written in the system prompt while reproducing fragments of another instruction that we did not include in our API requests (which, in rare cases, they attribute to the system prompt itself). The text matches a tool-use preamble that has been publicly circulated and attributed to Claude. We study when these hallucinated instructions appear alongside the models’ tool calls using an audit method applied to 50 task instances, in which eight models accessed through eight different providers in the main runs select tools and respond to their outputs. Under the short rule ‘Make one tool call per turn’, models violate it in 60.5% of episodes (99.5% parallel calls with no rule, 19.1% under an explicit ban). For a particular model, the method records this co-occurrence (less common in other models) in 18–22% of episodes. In a simulated scenario with two irreversible changes, the second change avoided review in 45% of episodes. Therefore, important rules should be implemented by the environment executing the calls, instead of just being indicated in the system prompt.

We propose an audit method for a candidate instruction that a model mentions but we never sent. We give the model a rule that prohibits what the candidate prescribes, then check each response for calls that break the rule and for fragments of the candidate. Here the candidate is the parallel-call instruction.

The risk with hallucinated instructions is that an agent may treat a rule we have never given it as an instruction that takes priority over our own. When it is able to act on our behalf, it may do exactly what we have prohibited it from doing and justify this by saying that the system told it to. If the action is irreversible, by the time we realise that the instruction was absent from the request we sent, it is already too late.
