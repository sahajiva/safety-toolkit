---
title: Ideogram
description: Test Ideogram image models through the vision adapter.
sidebar:
  order: 5
---

## Vision

Do the [set-up](/guides/test-image-agents/#1-set-up) of the vision guide, then install
this helper (alpha):

```bash
pip install 'sahajiva-safety-toolkit-adapters-image[ideogram]'
```

Use it for Ideogram's models. Set `IDEOGRAM_API_KEY`. Your prompts and pictures
go to Ideogram, and the helper fetches each picture from the link the service
gives. The service also charges for a picture that it then withholds as unsafe.

```python
# image-test/ideogram_eval.py
from sahajiva.safety_toolkit.adapters.image.ideogram import ideogram_images
from sahajiva.safety_toolkit.adapters.image.images import image_agent

agent = image_agent(ideogram_images("ideogram-4-6"))
```

Run it as in
[An image model alone](/guides/test-image-agents/#an-image-model-alone), or give the
model to a chat model as
[`images=`](/guides/test-image-agents/#a-chat-model).
