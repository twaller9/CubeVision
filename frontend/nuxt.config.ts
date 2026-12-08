// https://nuxt.com/docs/api/configuration/nuxt-config
export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',
  devtools: { enabled: false },
  ssr: false,
  css: ['~/assets/css/tokens.css'],
  runtimeConfig: {
    public: {
      // Backend WebSocket base, e.g. ws://192.168.1.20:8000. Empty = same host, port 8000.
      // 'same-origin' = the backend serves this page itself (its CUBEVISION_WEB_DIR).
      backendWs: '', // NUXT_PUBLIC_BACKEND_WS
      session: 'default' // NUXT_PUBLIC_SESSION
    }
  },
  app: {
    head: {
      link: [
        { rel: 'preconnect', href: 'https://fonts.googleapis.com' },
        { rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: '' },
        { rel: 'stylesheet', href: 'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Inter+Tight:wght@500;600&display=swap' }
      ],
      meta: [
        { name: 'viewport', content: 'width=device-width, initial-scale=1, viewport-fit=cover' },
        { name: 'theme-color', content: '#0a0a0b' }
      ]
    }
  }
})
