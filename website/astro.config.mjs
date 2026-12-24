import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://yf-gao.github.io',
  base: '/stringfold',
  integrations: [
    starlight({
      title: 'stringfold',
      description:
        'Turn 3D models into flat paper patterns for laser & craft cutters, with a step-by-step threading guide and live 3D folding preview.',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/yf-gao/stringfold',
        },
      ],
      customCss: ['./src/styles/starlight-custom.css'],
      expressiveCode: {
        defaultProps: {
          frame: 'none',
        },
      },
      sidebar: [
        {
          label: 'Start Here',
          items: [{ label: 'Getting Started', slug: 'docs/getting-started' }],
        },
        {
          label: 'Reference',
          items: [
            { label: 'CLI Reference', slug: 'docs/cli' },
            { label: 'Laser & Craft Presets', slug: 'docs/presets' },
            { label: 'Output Files', slug: 'docs/outputs' },
          ],
        },
        {
          label: 'Under the Hood',
          items: [
            { label: 'How Stringfold Works', slug: 'docs/how-it-works' },
          ],
        },
      ],
    }),
  ],
});
