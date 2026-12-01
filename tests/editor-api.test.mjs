import test from 'node:test'
import assert from 'node:assert/strict'
import { articleSlug, articlePath, encodeContent, decodeContent, readArticle, verifyToken, saveArticleFile } from '../website/.vitepress/theme/github-editor-api.mjs'
const token = 'github_pat_test_only'
const sha = 'a'.repeat(40)
const nextSha = 'b'.repeat(40)
const commit = 'c'.repeat(40)
const source = '# 中文 🌱\n\n$$x^2$$\n'
const ok = data => new Response(JSON.stringify(data), { status: 200 })
function mock(t, fn) { t.mock.method(globalThis, 'fetch', fn) }

test('only known article shape is mapped, including project base independent relative path', () => {
  assert.equal(articleSlug('articles/deimv2/index.md'), 'deimv2')
  assert.equal(articleSlug('articles/index.md'), '')
  assert.equal(articleSlug('index.md'), '')
  assert.equal(articlePath('yolo11-yolo26'), 'website/articles/yolo11-yolo26/index.md')
  for (const slug of ['../README', 'deimv2/assets', '', 'a%2fb', 'x?y']) assert.throws(() => articlePath(slug))
})
test('UTF-8 round trip, including large input and BOM', () => {
  for (const value of ['', source, '\uFEFF' + source, source.repeat(5000)]) assert.equal(decodeContent(encodeContent(value)), value)
})
test('read public article without credentials and require valid blob SHA', async t => {
  mock(t, async (url, options) => {
    assert.equal(url, 'https://api.github.com/repos/zhanghuiwan/knowledge-base/contents/website/articles/deimv2/index.md?ref=main')
    assert.equal(options.headers.Authorization, undefined)
    assert.equal(options.credentials, 'omit')
    assert.equal(options.redirect, 'error')
    return ok({type:'file',encoding:'base64',content:encodeContent(source),sha})
  })
  assert.deepEqual(await readArticle('deimv2'), {content:source,sha})
})
test('verify owner identity and repository without writing', async t => {
  let calls = 0
  mock(t, async (url, options) => {
    calls++
    assert.equal(options.headers.Authorization, 'Bearer ' + token)
    assert.equal(options.method, undefined)
    assert.ok(url.startsWith('https://api.github.com/'))
    return ok(url.endsWith('/user') ? {login:'zhanghuiwan'} : {full_name:'zhanghuiwan/knowledge-base',permissions:{push:true}})
  })
  assert.equal(await verifyToken(token), 'zhanghuiwan')
  assert.equal(calls, 2)
  await assert.rejects(verifyToken('ghp_invalid'))
  assert.equal(calls, 2)
})
test('reject other account and unauthorized response', async t => {
  const f = t.mock.method(globalThis, 'fetch', async () => ok({login:'other'}))
  await assert.rejects(verifyToken(token), /所有者/)
  assert.equal(f.mock.callCount(), 1)
  f.mock.mockImplementation(async () => new Response('{}',{status:401}))
  await assert.rejects(verifyToken(token), {status:401})
})
test('save sends correct UTF-8, original SHA and branch to fixed repository only', async t => {
  mock(t, async (url, options) => {
    assert.equal(url, 'https://api.github.com/repos/zhanghuiwan/knowledge-base/contents/website/articles/deimv2/index.md')
    assert.equal(options.method, 'PUT')
    assert.equal(options.headers.Authorization, 'Bearer ' + token)
    assert.deepEqual(JSON.parse(options.body), {message:'docs: update deimv2',content:encodeContent(source),sha,branch:'main'})
    return ok({content:{sha:nextSha},commit:{sha:commit}})
  })
  assert.deepEqual(await saveArticleFile('deimv2',source,sha,token), {sha:nextSha,commitUrl:'https://github.com/zhanghuiwan/knowledge-base/commit/'+commit})
})
test('reject missing auth, bad path and SHA before network', async t => {
  const f = t.mock.method(globalThis, 'fetch', async () => {throw Error('unexpected')})
  await assert.rejects(saveArticleFile('deimv2',source,sha,null))
  await assert.rejects(saveArticleFile('deimv2',source,'bad',token))
  await assert.rejects(saveArticleFile('../README',source,sha,token))
  assert.equal(f.mock.callCount(), 0)
})
test('preserve HTTP failure categories, no automatic overwrite or retry', async t => {
  for (const status of [401,403,409,422]) {
    const f = t.mock.method(globalThis, 'fetch', async () => new Response('{}',{status}))
    await assert.rejects(saveArticleFile('deimv2',source,sha,token), {status})
    assert.equal(f.mock.callCount(), 1)
    f.mock.restore()
  }
})
