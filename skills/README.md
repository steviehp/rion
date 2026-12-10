# Skills

Type `/` in Rion's chat box to use one. Each `.md` file here is a skill. The frontmatter says what it
is, and the body is the prompt, with `{input}` replaced by what you type after the skill name.

```
---
name: compare            # what you type after /
description: Compare two companies or things
action: prompt           # prompt (default) | research (opens Research) | doc (new document)
placeholder: Ford and Toyota
---
Compare {input}.
```

Keep prompts in the shapes Rion was trained on ("Tell me about …", "Compare … and …"). The 500M
follows plain questions far better than long instructions.
