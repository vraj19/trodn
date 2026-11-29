import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const frontendRoot = dirname(fileURLToPath(import.meta.url));
const repositoryRoot = resolve(frontendRoot, "../../..");

export default defineConfig({
  root: frontendRoot,

  plugins: [react()],

  resolve: {
    dedupe: ["react", "react-dom"],
  },

  server: {
    port: 5173,
    fs: {
      allow: [repositoryRoot],
    },
  },

  test: {
    environment: "jsdom",

    setupFiles: [
      resolve(frontendRoot, "src/test/setup.ts"),
    ],

    include: [
      "../../../tests/unit/console/frontend/**/*.test.tsx",
    ],
  },
});