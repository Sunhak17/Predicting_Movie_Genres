import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api requests are forwarded to the FastAPI backend, so no CORS setup is needed
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  preview: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
