import BlogTheme from '@sugarat/theme'
import type { Theme } from 'vitepress'
import Roadmap from './components/Roadmap.vue'

// @ts-ignore
import bgValley from './assets/bg-valley.jpg'
import './custom.css'

// 首页背景图候选，每次打开网站随机选一张
const homeBackgrounds = [bgValley]

export default {
    extends: BlogTheme,
    enhanceApp({ app }) {
        app.component('Roadmap', Roadmap)

        // 只在浏览器里执行（构建网站时没有 document）
        if (typeof window !== 'undefined') {
            // 主题首页的友链组件会跟随系统浅色模式，把 force-dark 盖掉
            // 提前在浏览器里存好 "dark"，让它也保持深色
            try {
                localStorage.setItem('vitepress-theme-appearance', 'dark')
            } catch {}

            const pick = homeBackgrounds[Math.floor(Math.random() * homeBackgrounds.length)]
            document.documentElement.style.setProperty('--home-bg', `url(${pick})`)
        }
    }
} satisfies Theme