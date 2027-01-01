# Components

Astro components used by the docs site.

## `Facts.astro` and `Cards.astro`

Two wrappers that replace most tables, for use in `.mdx` pages. Each takes a
plain markdown list as its content and needs no JavaScript. Styles are in
`src/styles/custom.css`.

- `<Facts>`: each item starts with a bold term (an option, a field, a name)
  and the rest is its description. The term gets its own line, so nothing
  scrolls sideways on a phone.
- `<Cards columns={2 | 3}>`: each item is one link (the card title) and one
  line of text. The whole card is the link.

Keep a real table only to compare a few items across a few attributes: at
most 5 body rows and 4 columns. `tests/home-and-links.test.ts` enforces that
limit on the built site.

## `MCPFooter.astro`

Starlight footer override. It adds one line with the lab link and a pointer to
the docs MCP server on every page, and drops the default footer on the splash
home page so that page fits one screen. Configured via `astro.config.mjs` Starlight overrides.
