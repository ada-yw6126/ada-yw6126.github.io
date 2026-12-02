import { defineConfig } from 'vitepress'

// 导入主题的配置
// @ts-ignore
import { blogTheme } from './blog-theme.ts'

// 如果使用 GitHub/Gitee Pages 等公共平台部署
// 通常需要修改 base 路径，通常为“/仓库名/”
// 如果项目名已经为 name.github.io 域名，则不需要修改！
// const base = process.env.GITHUB_ACTIONS === 'true'
//   ? '/vitepress-blog-sugar-template/'
//   : '/'

// Vitepress 默认配置
// 详见文档：https://vitepress.dev/reference/site-config
export default defineConfig({
  // 继承博客主题(@sugarat/theme)
  extends: blogTheme,
  appearance: 'force-dark',
  // 开启数学公式（需要安装 markdown-it-mathjax3@^4）
  markdown: {
    math: true
  },
  // base,
  lang: 'en-US',
  title: 'Leo\'s notebook',
  description: 'Reinforcement study',
  // lastUpdated: true,
  // 详见：https://vitepress.dev/zh/reference/site-config#head
  head: [
    ['link', { rel: 'icon', href: '/favicon.ico' }],
    ['script', {
      defer: '',
      src: 'https://cloud.umami.is/script.js',
      'data-website-id': '3889363e-56bb-4b6a-8fd9-55449a2f55aa',
      'data-domains': 'ada-yw6126.github.io'
    }]
  ],
  themeConfig: {
    // 展示 2,3 级标题在目录中
    outline: {
      level: [2, 3],
      label: 'Content'
    },
    // 默认文案修改
    returnToTopLabel: 'Return To Top',
    sidebarMenuLabel: 'Related Article',
    lastUpdated: {
      text: 'Last updated',
      formatOptions: {
        dateStyle: 'medium',
        timeStyle: 'short',
        forceLocale: true
      }
    },

    // 设置logo
    logo: '/logo.png',
    // editLink: {
    //   pattern:
    //     'https://github.com/ATQQ/sugar-blog/tree/master/packages/blogpress/:path',
    //   text: '去 GitHub 上编辑内容'
    // },
    nav: [
      { text: 'Roadmap', link: '/roadmap' },
      { text: 'About Me', link: '/about' }
    ],
    socialLinks: [
      {
        icon: 'github',
        link: 'https://github.com/ada-yw6126'
      }
    ]
  }
})