import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";
export default defineConfig({
  plugins: [tailwindcss()],
  server: {
    proxy: {
      "/meta": "http://127.0.0.1:8000",
      "/gallery": "http://127.0.0.1:8000",
      "/samples": "http://127.0.0.1:8000",
      "/objects": "http://127.0.0.1:8000",
      "/thumbnails": "http://127.0.0.1:8000",
      "/eda": "http://127.0.0.1:8000",
      "/evaluation": "http://127.0.0.1:8000",
      "/search": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
