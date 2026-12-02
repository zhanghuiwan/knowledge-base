import DefaultTheme from 'vitepress/theme'
import { defineComponent, h, nextTick, onMounted, onBeforeUnmount, watch } from 'vue'
import { useRoute } from 'vitepress'
import ArticleEditor from './components/ArticleEditor.vue'
import { renderMermaid } from './mermaid-renderer'
import './custom.css'

const Layout = defineComponent({
  name: 'KnowledgeBaseLayout',
  setup() {
    const route = useRoute()
    let observer: MutationObserver | undefined
    let scheduled = false
    const render = async () => {
      scheduled = false
      await nextTick()
      const doc = document.querySelector('.VPDoc .vp-doc')
      if (doc) await renderMermaid(doc)
    }
    const schedule = () => {
      if (scheduled) return
      scheduled = true
      void render()
    }
    onMounted(() => {
      observer = new MutationObserver(() => {
        if (document.querySelector('.VPDoc .vp-doc pre.mermaid:not([data-mermaid-state])')) schedule()
      })
      observer.observe(document.body, { childList: true, subtree: true })
      schedule()
    })
    watch(() => route.path, schedule, { flush: 'post' })
    onBeforeUnmount(() => observer?.disconnect())
    return () => h(DefaultTheme.Layout, null, {
      'nav-bar-content-after': () => h(ArticleEditor)
    })
  }
})

export default { extends: DefaultTheme, Layout }
