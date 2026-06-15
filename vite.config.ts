import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import path from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "client", "src"),
      "@shared": path.resolve(import.meta.dirname, "shared"),
    },
  },
  root: path.resolve(import.meta.dirname, "client"),
  publicDir: path.resolve(import.meta.dirname, "client", "public"),
  build: {
    outDir: path.resolve(import.meta.dirname, "dist"),
    emptyOutDir: true,
    rollupOptions: {
      plugins: [
        {
          name: "stub-webgpu",
          resolveId(id) {
            if (id === "@tensorflow/tfjs-backend-webgpu") return id;
          },
          load(id) {
            if (id === "@tensorflow/tfjs-backend-webgpu") {
              return "export const WebGPUBackend = undefined; export const webgpu_util = {};";
            }
          },
        },
      ],
    },
  },
  optimizeDeps: {
    exclude: ["@tensorflow/tfjs-backend-webgpu"],
  },
});