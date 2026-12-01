# Knowledge Base Inline Editor Worker

This Worker is the private write gateway for the embedded Markdown editor. The public VitePress site remains static; the Worker exchanges a GitHub OAuth authorization code server-side and commits only article Markdown files.

## Security model

- Only the GitHub account configured by \`GITHUB_ALLOWED_USER\` can sign in.
- The OAuth token never enters browser JavaScript. The Worker wraps it in a short-lived AES-GCM encrypted session token; the browser keeps that opaque token in memory only.
- API CORS is restricted to the exact GitHub Pages origin.
- Read/write API paths are restricted to \`website/articles/<slug>/index.md\`.
- Writes use the GitHub Contents API with the SHA loaded when the editor opened the article. A stale SHA returns a conflict instead of overwriting newer content.
- The OAuth app requests \`public_repo\`, because this repository is public. The Worker still restricts every operation to this one repository and the configured user.

## 1. Create a GitHub OAuth App

Open GitHub → Settings → Developer settings → OAuth Apps → New OAuth App.

Use:

- Application name: \`Knowledge Base Editor\`
- Homepage URL: \`https://zhanghuiwan.github.io/knowledge-base/\`
- Authorization callback URL: \`https://<your-worker-subdomain>.workers.dev/auth/callback\`

Copy the Client ID and generate a Client Secret. Do not commit either secret.

## 2. Deploy the Worker

Install Node.js 20+ and authenticate Wrangler:

\`\`\`bash
npx wrangler@latest login
\`\`\`

From the repository root:

\`\`\`bash
npx wrangler@latest deploy --config services/editor-worker/wrangler.toml
\`\`\`

The first deploy creates a \`workers.dev\` URL. Keep it for the next steps.

You can deploy with Wrangler directly, or configure GitHub repository secrets and run the **Deploy Article Editor Worker** workflow from the Actions tab.

For the workflow route, add these repository secrets under Settings → Secrets and variables → Actions:

- `CLOUDFLARE_API_TOKEN`
- `CLOUDFLARE_ACCOUNT_ID`
- `GITHUB_OAUTH_CLIENT_ID`
- `GITHUB_OAUTH_CLIENT_SECRET`
- `EDITOR_SESSION_SECRET`

Then run the workflow manually. It deploys the Worker and uploads the three Worker secrets to Cloudflare. The secrets are not written to the repository.

## 3. Configure secrets

Run these commands from the repository root, replacing the values locally:

\`\`\`bash
npx wrangler@latest secret put GITHUB_OAUTH_CLIENT_ID --config services/editor-worker/wrangler.toml
npx wrangler@latest secret put GITHUB_OAUTH_CLIENT_SECRET --config services/editor-worker/wrangler.toml
npx wrangler@latest secret put SESSION_SECRET --config services/editor-worker/wrangler.toml
\`\`\`

For \`SESSION_SECRET\`, generate a random value, for example:

\`\`\`bash
openssl rand -base64 48
\`\`\`

Never paste secrets into the repository, website config, issue, or chat.

## 4. Connect the website

Edit \`website/.vitepress/theme/editor-config.ts\` and set:

\`\`\`ts
export const EDITOR_API_BASE = 'https://<your-worker-subdomain>.workers.dev'
\`\`\`

Commit and push that one-line configuration change. GitHub Actions will rebuild the Pages site.

Check the Worker:

\`\`\`bash
curl https://<your-worker-subdomain>.workers.dev/health
\`\`\`

It should return \`{"ok":true,"service":"knowledge-base-editor"}\`.

## 5. Test the editor

1. Open any article on the knowledge-base website.
2. Click **网页内编辑**.
3. Click **登录 GitHub** and authorize with the allowed account \`zhanghuiwan\`.
4. Edit a short sentence and save.
5. Confirm a commit appears in \`zhanghuiwan/knowledge-base\`, then wait for the Pages deployment.

The GitHub-native **在 GitHub 上编辑本文** link remains available independently of the Worker.

## Local checks

\`\`\`bash
npm run test:editor
npm run build
\`\`\`

## Operational notes

- The Worker writes directly to the configured \`main\` branch, so the existing GitHub Actions Pages deployment runs after each successful save.
- Session tokens expire after eight hours and are not persisted in localStorage or sessionStorage.
- If GitHub reports a stale file SHA, reload the latest version and re-apply the intended change.
- If the Worker is unavailable or not configured, use the GitHub-native edit link. The embedded editor remains available for preview and Markdown download.
