// SPDX-License-Identifier: Apache-2.0

import { defineConfig } from 'vitest/config';

/**
 * Docs-site vitest configuration.
 *
 * `fileParallelism` is disabled because every test file in this app spawns a
 * full `astro build` (build smoke test, llms.txt generation test, future link
 * checks). Running them concurrently races on Vite's `node_modules/.vite/deps`
 * optimizer cache and intermittently fails with `ENOTEMPTY` on rename. Serial
 * execution costs ~3s extra per build but is reliable.
 */
export default defineConfig({
  test: {
    fileParallelism: false,
    include: ['tests/**/*.{test,spec}.ts'],
  },
});
