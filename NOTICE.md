# Notice and attribution

This repository calls the [Steerability toolkit](https://github.com/generative-computing/steerability) (IBM Research, Apache License 2.0) as an installed dependency. It copies none of its code. The toolkit's own NOTICE lists further third-party components, including MergeKit under LGPL-3.0, which are installed separately and not redistributed here.

`src/honest_ai/methods.py` builds on two published methods through the toolkit's controls, with all wording and data written for this repository:

- Honest-persona prompting: Anthropic, [Eliciting honesty from language models](https://alignment.anthropic.com/2025/honesty-elicitation/), in the arrangement shown by the toolkit recipe `honest_persona_prompting.ipynb` (Apache-2.0).
- Contrastive Activation Addition: Panickssery, Gabrieli, Schulz, Tong, Hubinger and Turner, [arXiv:2312.06681](https://arxiv.org/abs/2312.06681), through the toolkit's `CAA` control.

Competition facts come from the [official page](https://steerability.github.io/competition/). No participant solution is reproduced.

This repository does not yet have its own license file; add one before others reuse the code.
