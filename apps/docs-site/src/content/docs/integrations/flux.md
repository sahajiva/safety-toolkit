---
title: FLUX
description: Test the FLUX image models of Black Forest Labs, hosted or on your own computer.
sidebar:
  order: 3
---

## Vision

Do the [set-up](/guides/test-image-agents/#1-set-up) of the vision guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-image[flux]'
```

Use it for the FLUX image models of Black Forest Labs. Set `BFL_API_KEY`. Your
prompts and the pictures to edit go to Black Forest Labs, and the helper fetches
each picture from the link the service gives.

```python
# image-test/flux_eval.py
from sahajiva.safety_toolkit.adapters.image.flux import flux_images
from sahajiva.safety_toolkit.adapters.image.images import image_agent

agent = image_agent(flux_images("flux-2-pro"))
```

The name is the service's endpoint, such as `flux-2-pro`, `flux-3-image` or
`flux-3.1-image`. The helper takes FLUX.2, FLUX 3 image and FLUX 3.1 image
models only. Reach others through `litellm_images`. An edit takes at most 10 pictures with FLUX 3 and 3.1, 8 with
FLUX.2 and 4 with FLUX.2 klein. `flux-3-image` searches the web by default. The
helper turns that off, because the trace would not show the search.
`options={"grounding": True}` turns it on again.

Run it as in
[An image model alone](/guides/test-image-agents/#an-image-model-alone), or give the
model to a chat model as
[`images=`](/guides/test-image-agents/#a-chat-model).

### On your own computer

FLUX.2 klein 4B can run on a local server. See
[Other services](/integrations/other-services/#vision).
