import { defineConfig } from 'vite';
import typegpuPlugin from 'unplugin-typegpu/vite';

export default defineConfig({
  plugins: [typegpuPlugin({})],
  server: {
    port: 5178,
  },
  build: {
    target: 'es2022',
  },
});
