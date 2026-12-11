import ts from 'typescript'

// 画面に出る文に, 使わない語と関数の名前が入っていないことを確認する. 使わない語は ML-Studio の
// docs/DESIGN.md の「言い換える語」と ML/CLAUDE.md の表の語. 見るのは frontend の文字列と JSX の
// 文字のうち日本語を含むもので, コメントとテストは除く. backend の文字列と README, GUIDE は
// backend の tests/test_screen_words.py が見る (語の表は同じ)

/** 使わない語と, 代わりに使う語. 動詞の「確かめる」「知らせる」と, 「文字の誤り率」「窓口」「お知らせ」は通す */
const WORDS: [RegExp, string][] = [
  [/利用者/g, 'ユーザー'],
  [/(?<!お)知らせ(?=[のがをはもと])/g, '通知'],
  [/確かめ(?=[のがをはもと]|なし)/g, '確認'],
  [/誤り(?!率)/g, 'エラー'],
  [/札/g, 'バッジ'],
  [/窓(?!口)/g, 'ダイアログ'],
  [/つなぐ先/g, '接続先'],
  [/経路/g, 'パス, エンドポイント'],
  [/見回り/g, '定期チェック'],
  [/起こし直|流し直/g, '再実行'],
  [/待ちきれ/g, 'タイムアウト'],
  [/機械の負荷/g, 'PC の負荷'],
  [/一式/g, '推論パッケージ'],
  [/殻/g, 'ML-Studio'],
  [/(?<!出)版/g, 'バージョン'],
  [/答え残し/g, '答えていない問い'],
  [/段に依らな/g, '段に関係のない'],
]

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
  // 複数行の文字列は書き出すコードの雛形なので, 関数の名前を見ない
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
  expect(foundWords('x = load_items(path)\n# 雛形')).toEqual([])
  expect(foundWords('# 推論では read_items(path) で読む')).toEqual(['read_items( (関数の名前)'])
  // コメントは見ない
  expect(screenTexts('a.ts', "// 利用者\nconst a = 'ユーザー'")).toEqual([
    { line: 2, text: 'ユーザー' },
  ])
})
