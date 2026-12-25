/** 「学習を開始」を押せない間の様子 */
export type LaunchWait = {
  /** このプロジェクトに動いている学習があるか */
  running: boolean
  /** 環境が必要かをまだ読んでいないか (学習の準備の確認の途中) */
  checkingEnvironment: boolean
  /** 環境を確認し直しているか (環境のジョブの進み具合は別のパネルが出す) */
  recheckingEnvironment: boolean
  /** Colab を選んでいて, この PC の環境のジョブが動いている途中か */
  buildingEnvironment: boolean
  /** 選んだ学習の設定を読み込んでいる途中か */
  loadingConfig: boolean
  /** Colab で学習する場合に, まだ押せない理由 (押せる場合と, この PC で学習する場合は null) */
  colab: string | null
}

/**
 * 「学習を開始」を押せない理由の文. 押せない理由が他の所 (追加の依存の通知, 環境のパネル,
 * 要約のスクリプトの欄) に出ている場合と, 押せる場合は null
 *
 * 動いている学習を先に出す. 待てば押せるようになる確認より, 終わるまで押せないことの方が
 * 次にすることを変えるため
 */
export function launchWaitReason(wait: LaunchWait): string | null {
  if (wait.running) {
    return '学習が動いています。同じ学習が 2 つ動かないように、終わるまで次の学習は始められません。進み具合は上のカードで確認できます。'
  }
  if (wait.checkingEnvironment) {
    return '学習に使う環境を確認しています。終わると押せます。初めての確認は数十秒かかることがあります。'
  }
  if (wait.recheckingEnvironment) {
    return '学習に使う環境を確認し直しています。終わると押せます。'
  }
  if (wait.buildingEnvironment) {
    return 'この PC の学習に使う環境を作っています。終わると押せます。'
  }
  if (wait.loadingConfig) {
    return '学習の設定を読み込んでいます。終わると押せます。'
  }
  return wait.colab
}
