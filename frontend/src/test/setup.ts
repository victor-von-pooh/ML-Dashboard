import '@testing-library/jest-dom/vitest'
import { configure } from '@testing-library/react'

import { setNames } from '../lib/names'
import names from './names.json'

// ファイルで最初に動くテストには, モジュールを読んで画面を初めて描く時間もかかるので, CI の遅い
// 機械では既定の 1 秒を超えることがある. 同じことが起こりうるテストが多いので, findBy と waitFor の
// 既定の待ちをまとめて 3 秒にする. 見つからないときは, テストの時間切れではなく findBy のエラー
// (何を探したか) で落ちるよう, テストの上限の 5 秒より短くする
configure({ asyncUtilTimeout: 3000 })

// 画面の指標の名前は, 実際に動かすアプリでは, バックエンドの /api/names から読む. テストでは同じ中身のコピー
// (names.json. バックエンドのテストが /api/names と同じかを確かめる) を先に置く
setNames(names)
