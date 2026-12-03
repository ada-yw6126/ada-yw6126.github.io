// 主题独有配置
import { getThemeConfig } from '@sugarat/theme/node'

// 开启RSS支持（RSS配置）
// import type { Theme } from '@sugarat/theme'

// const baseUrl = 'https://sugarat.top'
// const RSS: Theme.RSSOptions = {
//   title: '粥里有勺糖',
//   baseUrl,
//   copyright: 'Copyright (c) 2018-present, 粥里有勺糖',
//   description: '你的指尖,拥有改变世界的力量（大前端相关技术分享）',
//   language: 'zh-cn',
//   image: 'https://img.cdn.sugarat.top/mdImg/MTY3NDk5NTE2NzAzMA==674995167030',
//   favicon: 'https://sugarat.top/favicon.ico',
// }

// 所有配置项，详见文档: https://theme.sugarat.top/
// @ts-ignore
const blogTheme = getThemeConfig({
  // 开启RSS支持
  // RSS,

  // 搜索
  // 默认开启pagefind离线的全文搜索支持（如使用其它的可以设置为false）
  // search: false,

  // 默认关闭 markdown 图表支持（开启会增加一定的构建耗时）
  // mermaid: false

  // 页脚
  footer: {
    // message 字段支持配置为HTML内容，配置多条可以配置为数组
    // message: '下面 的内容和图标都是可以修改的噢（当然本条内容也是可以隐藏的）',
    version: false,
    copyright: 'Leo\'s notebook',
    // icpRecord: {
    //   name: '蜀ICP备19011724号',
    //   link: 'https://beian.miit.gov.cn/'
    // },
    // securityRecord: {
    //   name: '公网安备xxxxx',
    //   link: 'https://www.beian.gov.cn/portal/index.do'
    // },
  },

  // 主题色修改
  themeColor: 'el-blue',

  // 文章默认作者
  author: 'Leo',

  // 首页头像卡片下面的三个统计
  home: {
    analysis: {
      articles: {
        title: ['Posts', 'This month', 'This week']
      }
    }
  },
  //评论
  comment: {
    type: 'giscus',
    options: {
      repo: 'ada-yw6126/ada-yw6126.github.io',
      repoId: 'R_kgDOWB0Dlw',
      category: 'Announcements',
      categoryId: 'DIC_kwDOWB0Dl84DMhXo',
      mapping: 'pathname',
      inputPosition: 'top',
      lang: 'en',
      // @ts-ignore 补丁加的字段，类型里没有
      theme: 'transparent_dark'   // ← 新加：换成你第 1 步选的名字
    },
    label: 'Comment',             // ← 新加：右下角浮动按钮的"评论"改成英文
    mobileMinify: true
  },

// 精选文章卡片
  hotArticle: {
    title: '🔥 Featured',
    empty: 'Nothing featured yet'
  },

// 标签卡片
  homeTags: {
    title: '🏷️ Tags'
  },

// 文章页左侧的"相关文章"
  recommend: {
    title: '📚 Related',
    empty: 'No related posts'
  },

  // // 友链
  // friend: [
  //   {
  //     nickname: '粥里有勺糖',
  //     des: '你的指尖用于改变世界的力量',
  //     avatar:
  //       'https://img.cdn.sugarat.top/mdImg/MTY3NDk5NTE2NzAzMA==674995167030~fmt.webp',
  //     url: 'https://sugarat.top',
  //   },
  //   {
  //     nickname: 'Vitepress',
  //     des: 'Vite & Vue Powered Static Site Generator',
  //     avatar:
  //       'https://vitepress.dev/vitepress-logo-large.webp',
  //     url: 'https://vitepress.dev/',
  //   },
  // ],

  // // 公告
  // popover: {
  //   title: '公告',
  //   body: [
  //     { type: 'text', content: '👇公众号👇---👇 微信 👇' },
  //     {
  //       type: 'image',
  //       src: 'https://img.cdn.sugarat.top/mdImg/MTYxNTAxODc2NTIxMA==615018765210~fmt.webp',
  //       alt: '粥里有勺糖微信二维码'
  //     },
  //     {
  //       type: 'text',
  //       content: '欢迎大家加群&私信交流'
  //     },
  //     {
  //       type: 'text',
  //       content: '文章首/文尾有群二维码',
  //       style: 'padding-top:0'
  //     },
  //     {
  //       type: 'button',
  //       content: '作者博客',
  //       link: 'https://sugarat.top'
  //     },
  //     {
  //       type: 'button',
  //       content: '加群交流',
  //       props: {
  //         type: 'success'
  //       },
  //       link: 'https://theme.sugarat.top/group.html',
  //     }
  //   ],
  //   duration: 0
  // },

  // 相对时间的文字（数字后面接的部分）
  formatShowDate: {
    justNow: 'just now',
    secondsAgo: ' seconds ago',
    minutesAgo: ' minutes ago',
    hoursAgo: ' hours ago',
    daysAgo: ' days ago',
    weeksAgo: ' weeks ago',
  },

// 文章标题下面那一行信息的文字
  article: {
    analyzeTitles: {
      inlineWordCount: '{{value}} words',
      inlineReadTime: '{{value}} min',
      wordCount: 'Word count',
      readTime: 'Reading time',
      author: 'Author',
      publishDate: 'Published',
      lastUpdated: 'Last updated',
    },
  },
})

export { blogTheme }
