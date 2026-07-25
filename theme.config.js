/**
 * @type {import('nextra-theme-docs').DocsThemeConfig}
 */
export default {
  logo: (
    <span className="mr-2 hidden font-extrabold md:inline">强化学习</span>
  ),
  sidebar: {
    defaultMenuCollapseLevel: 1
  },
  footer: {
    text: `MIT ${new Date().getFullYear()} © Yang Yang.`
  },
  docsRepositoryBase:
    'https://github.com/yang20150702/Reinforcement-learning/tree/main',
  editLink: {
    text: 'Edit this page on GitHub'
  },
  faviconGlyph: '✦',
  useNextSeoProps() {
    return {
      titleTemplate: '%s – 强化学习笔记'
    }
  }
}
