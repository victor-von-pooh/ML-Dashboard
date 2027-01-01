import ts from 'typescript'

import screenWords from './screenWords.json'

// 画面に出る文に, 使わない語と関数の名前が入っていないことを確認する. 使わない語の表は同じフォルダの
// screenWords.json で, ML-Studio の parts/screen-words.json の写し. 写しを直さず, 語を足すときは
// ML-Studio の正を直してから写す. 見るのは frontend の文字列と JSX の文字のうち日本語を含むもので,
// コメントとテストは除く. backend の文字列と README は backend の tests/test_screen_words.py
// が見る (同じ表の写しを読む)

/** 使わない語と, 代わりに使う語 (screenWords.json から読む). 動詞の「確かめる」「知らせる」と, 「文字の誤り率」「窓口」「お知らせ」は通す */
const WORDS: [RegExp, string][] = screenWords.map(({ pattern, instead }) => [
  new RegExp(pattern, 'g'),
  instead,
])

/** 画面の文に出る関数の名前 (コードを書かない人には意味が分からない) */
const FUNCTION = /(?<![\w.])describe_[a-z_]+|(?<![\w.])[a-z]+(?:_[a-z0-9]+)+\(/g

/** 画面に出してよい関数の名前 (ファイルと名前の組と, その理由). 今は無い */
const ALLOWED = new Set<string>([])

/** 日本語を含む文字列だけを画面の文とみなす (英字だけの鍵や値を除くため) */
const JAPANESE = /[぀-ヿ一-鿿]/

/** テストを除いた frontend のソース (パスから中身へ) */
const SOURCES = import.meta.glob<string>(
  ['./**/*.{ts,tsx}', '!./**/*.test.{ts,tsx}', '!./test/**', '!./**/*.d.ts'],
  { query: '?raw', import: 'default', eager: true },
)

/** 文に入っている使わない語と関数の名前 */
export function foundWords(text: string): string[] {
  const found = WORDS.flatMap(([pattern, instead]) =>
    [...text.matchAll(pattern)].map((match) => `${match[0]} (→ ${instead})`),
  )
  // 複数行の文字列は書き出すコードのテンプレートなので, 関数の名前を見ない
  if (!text.trim().includes('\n'))
    found.push(...[...text.matchAll(FUNCTION)].map((match) => `${match[0]} (関数の名前)`))
  return found
}

/** ファイルの文字列と JSX の文字 (行の番号と文字) */
function screenTexts(path: string, source: string): { line: number; text: string }[] {
  const kind = path.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS
  const file = ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true, kind)
  const texts: { line: number; text: string }[] = []
  const visit = (node: ts.Node) => {
    if (
      ts.isStringLiteral(node) ||
      ts.isNoSubstitutionTemplateLiteral(node) ||
      ts.isTemplateHead(node) ||
      ts.isTemplateMiddle(node) ||
      ts.isTemplateTail(node) ||
      ts.isJsxText(node)
    ) {
      // JSX の文字は折り返しの改行と字下げを 1 つの空白にする (画面では 1 行に並ぶため)
      const text = ts.isJsxText(node) ? node.text.replace(/\s+/g, ' ') : node.text
      if (JAPANESE.test(text))
        texts.push({ line: file.getLineAndCharacterOfPosition(node.getStart()).line + 1, text })
    }
    ts.forEachChild(node, visit)
  }
  visit(file)
  return texts
}

test('frontend の画面の文に, 使わない語と関数の名前が無い', () => {
  expect(Object.keys(SOURCES).length).toBeGreaterThan(10)
  const problems = Object.entries(SOURCES).flatMap(([path, source]) =>
    screenTexts(path, source).flatMap(({ line, text }) =>
      foundWords(text)
        .filter((word) => !ALLOWED.has(`${path} ${word.split(' ')[0]}`))
        .map((word) => `${path}:${line}: ${word}`),
    ),
  )
  expect(problems).toEqual([])
})

test('使わない語の形と, 使ってよい言い方を見分ける', () => {
  expect(foundWords('利用者が確かめの窓を開く')).toEqual([
    '利用者 (→ ユーザー)',
    '確かめ (→ 確認)',
    '窓 (→ ダイアログ)',
  ])
  expect(foundWords('値を確かめる。お知らせ。窓口。文字の誤り率')).toEqual([])
  expect(foundWords('ML-EDA の describe_groups で確認します')).toEqual([
    'describe_groups (関数の名前)',
  ])
  expect(foundWords('x = load_items(path)\n# テンプレート')).toEqual([])
  expect(foundWords('# 推論では read_items(path) で読む')).toEqual(['read_items( (関数の名前)'])
  // コメントは見ない
  expect(screenTexts('a.ts', "// 利用者\nconst a = 'ユーザー'")).toEqual([
    { line: 2, text: 'ユーザー' },
  ])
})
