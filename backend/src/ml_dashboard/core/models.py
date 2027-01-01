from typing import Any, Literal, Optional, Union

from ml_quest.verdict import column_label
from pydantic import BaseModel, Field, model_validator

# 実験の状態, unknown は中断したか実行中か分からないもの
RunStatus = Literal["running", "completed", "stopped", "failed", "unknown"]

# 監視する指標の向き
Mode = Literal["min", "max"]

# ファイルの種類
FileKind = Literal["image", "checkpoint", "text", "other"]

# 評価の指標の向き (小さいほど良いか, 大きいほど良いか)
Better = Literal["lower", "higher"]

# 目的変数の種類. class はクラスか目印で, 値の単位が無い. value は数
TargetKind = Literal["class", "value"]

# 守る指標の判定 (落ちた, 保った, 判断できない)
GuardState = Literal["dropped", "kept", "unknown"]


class ProjectInfo(BaseModel):
    id: str
    name: str
    path: str
    python: str
    created_at: str
    run_count: int
    latest_run: Optional[str]
    error: Optional[str] = None
    # このプロジェクトの場所を記録した問題の識別子と, 段に分けた問題の段の
    # 名前 (記録が無ければ両方 None. 段が 1 つの問題は part が None)
    problem_id: Optional[str] = None
    part: Optional[str] = None


class ProjectDetail(ProjectInfo):
    output_dirs: list[str]
    scripts: list[str]
    experiment_configs: list[str]


class ProjectCandidate(BaseModel):
    path: str
    name: str
    registered: bool


class RecordedProject(BaseModel):
    # ML-Pathfinder の問題の設定に記録された, 登録していないプロジェクト
    path: str
    name: str
    # 記録した問題の設定の名前と problem.yaml の場所
    problem: str
    problem_path: str
    # problem.yaml の更新時刻 (読めなければ None)
    updated_at: Optional[str] = None


class RecordedProjects(BaseModel):
    # 保存場所の problems, プロジェクト (更新の新しい順), 読まなかった問題の
    # 設定の理由 (新しいバージョンなど), 保存場所を読めない場合の理由
    root: str
    projects: list[RecordedProject]
    skipped: list[str]
    error: Optional[str] = None


class NextStep(BaseModel):
    # 段階の中でユーザーが次に押す物. label は押すボタンの文に近い句,
    # detail は理由の 1 行, path は段階のパスの頭からの行き先 (頭なら None)
    label: str
    detail: str
    path: Optional[str] = None


# 学習・評価の段階の進みの状態 (段階の進みと段ごとの進みで同じ)
ProgressState = Literal["skip", "blocked", "running", "stale", "done", "none"]


class StageProgress(BaseModel):
    # 学習・評価の段階の進み (ML-Studio の段階の並びに出す). state は skip,
    # blocked, running, stale, done, none. back は blocked と stale で
    # 戻る段階の鍵 (problem, data, model. 他は None). next は none と
    # stale での次の 1 手 (他は None)
    state: ProgressState
    summary: str
    back: Optional[Literal["problem", "data", "model"]] = None
    next: Optional[NextStep] = None


class PartProgress(BaseModel):
    # 段に分けた問題の 1 つの段の, 学習・評価の段階の進み
    name: str
    state: ProgressState
    summary: str
    # 上部のバーの「段」の欄で選べるか (名前の無い段は選べない)
    selectable: bool = True


class PartsProgress(BaseModel):
    # 段に分けた問題の段ごとの進み. current は上部のバーの「段」の欄で選んだ
    # 段 (選んでいなければ None). 段が 1 つの問題では parts は空
    current: Optional[str] = None
    parts: list[PartProgress] = Field(default_factory=list)


class ProblemProject(BaseModel):
    # ML-Pathfinder の問題の設定 1 件 (識別子で選んだもの) と, 記録した
    # 学習のプロジェクトとの対応
    id: str
    problem: str
    problem_path: str
    # 記録したプロジェクトの場所 (リンクを辿った場所. 開けなければ None)
    project_path: Optional[str] = None
    # そのプロジェクトを登録していれば, 登録の ID
    project_id: Optional[str] = None
    # 開けない理由 (記録が無い, 場所が無い, 新しいバージョンなど. 開ければ
    # None)
    reason: Optional[str] = None


class ProblemTraining(BaseModel):
    # ML-Pathfinder の問題の設定 1 件の, 学習で監視する指標と向き
    # (ML-Quest の受け渡しの training. ML-Found の trainer.monitor と
    # trainer.mode と同じ値)
    problem: str
    problem_path: str
    # 書き出したプロジェクトの記録 (リンクを辿った場所. 無ければ None)
    project_path: Optional[str] = None
    monitor: Optional[str] = None
    mode: Optional[Mode] = None
    # 値を渡せない理由 (選べなくなった作り方, 読めない設定など. 渡せれば None)
    reason: Optional[str] = None
    # problem.yaml の更新時刻 (読めなければ None)
    updated_at: Optional[str] = None


class ProblemTrainings(BaseModel):
    # 保存場所の problems, 問題の設定 (更新の新しい順), 保存場所を読めない
    # 場合の理由
    root: str
    problems: list[ProblemTraining]
    error: Optional[str] = None


class BestValue(BaseModel):
    monitor: str
    mode: Mode
    epoch: int
    value: float


class EarlyStop(BaseModel):
    # Early Stopping で止めたエポックと, 止めた理由の入力データ. monitor は監視
    # する指標, patience は待つ検証の回数, interval は検証の間隔 (エポック).
    # 記録と config から読めない値は None
    epoch: int
    monitor: Optional[str] = None
    patience: Optional[int] = None
    interval: Optional[int] = None


class Progress(BaseModel):
    phase: str
    epoch: int
    total_epochs: int
    batch: int
    total_batches: Optional[int]
    # フェーズの中の段階 (batches か epoch_end. 前のバージョンの ML-Found は
    # 書かない)
    stage: str = "batches"
    elapsed_sec: float
    updated_at: str
    start_epoch: int = 1


class RunModelSpec(BaseModel):
    # モデルの定義のコピーの記録 (ML-Found の source.yaml の model_spec).
    # path は config の model.spec の場所, status は copied (model_spec.yaml
    # に写した) か写さなかった理由 (知らない値もそのまま), sha256 は写した
    # 中身の SHA-256. 分からないものは None
    path: Optional[str] = None
    status: Optional[str] = None
    sha256: Optional[str] = None


class RunDatasetMark(BaseModel):
    # データセットの目印 (ML-Found の source.yaml の dataset). path は config
    # の data.dataset の場所, status は hashed (sha256 を求めた) か求めな
    # かった理由 (知らない値もそのまま), sha256 は dataset.yaml (ファイル 1
    # つのデータセットはそのファイル) の中身の SHA-256. 分からないものは None
    path: Optional[str] = None
    status: Optional[str] = None
    sha256: Optional[str] = None


class RunModel(BaseModel):
    # 実験が使ったモデルの定義の名前.
    # path は元の定義の場所 (コピーから起動し直した実験は辿った場所),
    # origin_known は元の場所が分かったか
    name: str
    path: str
    sha256: Optional[str] = None
    origin_known: bool = True


class ModelSpecInfo(BaseModel):
    # プロジェクトの models/ のモデルの定義 (候補). reason は選べない理由
    path: str
    name: str
    sha256: Optional[str] = None
    size: Optional[int] = None
    reason: Optional[str] = None


class ModelSpecList(BaseModel):
    # models/ の定義の一覧と, 一覧を作れない理由 (models/ が無いかリンク)
    specs: list[ModelSpecInfo] = []
    notice: Optional[str] = None
    # 起動の前の確認に使う default の config の model.spec (無ければ None.
    # 学習の起動の画面は, 無ければ候補の欄を出さない)
    default_spec: Optional[str] = None


# 候補のまとまりの候補の状態 (待つ, 学習中, 終わった, 取りやめた,
# 起動できなかった)
CandidateState = Literal[
    "waiting", "running", "finished", "cancelled", "failed"
]


class BatchCandidate(BaseModel):
    # 候補のまとまりの 1 つの候補. sha256 はまとまりを作ったときの定義の
    # 中身, mismatch は学習を始めた実験のコピーがそれと違うか
    path: str
    name: str
    sha256: str
    state: CandidateState = "waiting"
    job_id: Optional[str] = None
    reason: Optional[str] = None
    mismatch: bool = False


class BatchOwner(BaseModel):
    # まとまりを進めるダッシュボードのプロセス
    hostname: str
    pid: int
    started_at: str


class Batch(BaseModel):
    # 候補のまとまり (保存場所の batches/<ID>/batch.json)
    id: str
    project_id: str
    script: str
    default_config: Optional[str] = None
    created_at: str
    owner: BatchOwner
    candidates: list[BatchCandidate]
    # 次の候補が待っているジョブ (学習中の他のジョブ) の ID
    waiting_for: list[str] = []


class BatchInfo(Batch):
    # 画面に返すまとまり. 終わったか (待つ候補と学習中の候補が無い),
    # 持ち主がこのプロセスか
    project_name: Optional[str] = None
    finished: bool
    owned: bool


class RunSource(BaseModel):
    # 実験の起動のしかた (ML-Found の source.yaml). 実行したスクリプト,
    # default と experiment の config のパス, 「項目=値」の上書き, モデルの
    # 定義のコピー. 分からないものは None
    script: Optional[str] = None
    default: Optional[str] = None
    experiment: Optional[str] = None
    overrides: Optional[list[str]] = None
    model_spec: Optional[RunModelSpec] = None
    # データセットの目印 (欄の無い実験は None)
    dataset: Optional[RunDatasetMark] = None


class EvaluationValue(BaseModel):
    # 一覧と比較に出すテスト用 (と全ての行) の評価の 1 つの値 (1 行の表の
    # 数の列)
    evaluation: str
    column: str
    value: Optional[float]
    # 守る指標の表の値か
    guard: bool = False
    # 比べる相手との差の列 (<指標>_diff) か
    diff: bool = False
    # 指標の向き (分からなければ None)
    better: Optional[Better] = None
    # 比べる相手の名前 (評価の baseline)
    baseline: Optional[str] = None
    # 判定の表と損の差の表の相手ごとの値の, 見出しに出す相手の呼び方, 列の
    # 名前に @ で付ける相手の目印 (相手の種類から決める), その実験の相手の
    # 名前. 相手ごとの列でなければ全て None
    rival: Optional[str] = None
    rival_key: Optional[str] = None
    rival_name: Optional[str] = None


class GuardCheck(BaseModel):
    # テスト用 (と全ての行) の守る指標の表の判定. dropped は落ちた指標と
    # 一番悪い差, unknown は判断できなかった理由
    state: GuardState
    dropped: list[str] = []
    unknown: list[str] = []


class ValueUnit(BaseModel):
    # 目的変数の値の単位. name は画面に出す名前 (「元の単位」か「対数変換を
    # かけた後の単位」など), key は手順が同じかを比べる値, scales は手順の
    # 最後の標準化などで割る数 (正解の列ごと), scale_name はその数の名前
    # (「標準偏差」など). key が同じでも scales が違えば単位が違う
    name: str
    key: str
    scales: list[float] = []
    scale_name: Optional[str] = None


class RunEvaluations(BaseModel):
    # 一覧と比較に出すテスト用 (と全ての行) の評価の値と守る指標の判定
    # (守る指標の表が無ければ guard は None). 読めない場合の理由.
    # positive は当たりとして数えたクラス (データに書いてある値. 損と見逃しの
    # 数を比べてよい実験かを画面で見分けるため. 分からなければ None).
    # value_unit は回帰と予測のずれを数えた値の単位 (同じ理由. 分から
    # なければ None)
    values: list[EvaluationValue] = []
    guard: Optional[GuardCheck] = None
    notice: Optional[str] = None
    positive: Optional[str] = None
    value_unit: Optional[ValueUnit] = None


class RunStep(BaseModel):
    # 前処理のレシピにある手順 1 つ (ML-EDA の手順名 op と, 対象の列.
    # 列を書かない手順は空)
    op: str
    columns: list[str] = []


class RunReading(BaseModel):
    # 元のデータの読み方 (データセットの説明の source にある ML-EDA の
    # 読み込みの名前 loader と設定 options. 条件から作る列 derive を含む)
    loader: str
    options: dict[str, Any] = {}


class RunInputs(BaseModel):
    # 実験が学習に使った入力の列 (features), 前処理の手順 (steps), 元の
    # データの読み方 (reading). 推論パッケージにコピーしたデータセットの
    # 説明とレシピから読む. 読めないものは None
    features: Optional[list[str]] = None
    steps: Optional[list[RunStep]] = None
    reading: Optional[RunReading] = None


# 結果の良し悪しの判定 (good: 緑, unclear: 黄, bad: 赤, unknown: 灰)
VerdictLevel = Literal["good", "unclear", "bad", "unknown"]


class ColumnVerdict(BaseModel):
    # 問題の設定で選んだ指標で, 予測する列ごとに最も手強い相手と比べた判定.
    # metric は指標 (mae, rmse, loss, accuracy など), metric_name は画面の
    # 名前, value はモデルの値, trivial_name と trivial_value は相手の名前と
    # 値, skill は差の割合 (求められなければ None), small は緑で差の割合が
    # 小さいか, p_value は観た差の向きの片側の確率 (検定しなければ None),
    # rows は相手の行の数, label は画面に出す列の語 (ML-Quest の
    # column_label. 推論の段階の結論の画面と同じ語にするため)
    column: str
    metric: str
    metric_name: str
    value: float
    trivial_name: str
    trivial_value: float
    skill: Optional[float] = None
    level: VerdictLevel
    small: bool = False
    p_value: Optional[float] = None
    rows: int
    label: str = ""

    @model_validator(mode="before")
    @classmethod
    def fill_label(cls, data: Any) -> Any:
        """
        列の語が無い値に, ML-Quest の column_label の語を足す関数

        Parameters
        ----------
        data: Any
            受け取った値

        Returns
        ----------
        filled: Any
            辞書で label が無ければ, level, small, skill から決めた語を
            足した辞書. 他はそのまま
        """
        filled = data
        if isinstance(data, dict) and not data.get("label"):
            filled = {
                **data,
                "label": column_label(
                    data.get("level"), data.get("small"), data.get("skill")
                ),
            }

        return filled


class ChainVerdict(BaseModel):
    # 段に分けた問題の最後の段の実験に並べる, 推論の段階が数えた段を
    # つないだ判定 (ML-Provide の result.yaml の chain_verdict のコピー).
    # level は判定の色, label はラベル (「差がはっきりしない」など), heading
    # は理由の見出し, reason は理由の文. コピーが無ければ, それらは None で
    # note に推論の段階で出ると案内する文. stale_note は, 元の実験の評価が
    # コピーで判定を確かめた時刻より後に変わったときに添える文 (他は None)
    level: Optional[VerdictLevel] = None
    label: Optional[str] = None
    heading: Optional[str] = None
    reason: Optional[str] = None
    note: Optional[str] = None
    stale_note: Optional[str] = None


class Verdict(BaseModel):
    # 単純な答え (いつも一番多い答えか平均) と比べた判定. title は見出し,
    # text は数を入れた 1 文, chance は偶然で起きる見込みの文 (判定でき
    # なければ text と chance は None で reason に理由). split は使った分割
    # (test か valid), p_value は観た差の向きの片側の確率. columns は選んだ
    # 指標で列ごとに判定した結果 (列ごとに判定しなければ空). recorded は
    # 判定に使う評価を記録した実験か (記録が無くて判定できないときだけ False).
    # measure は何で判定したか (損の差の表 decision か, 指標 metric).
    # metric_verdict は損の差で判定したときの指標の判定 (他は None).
    # part_note は段に分けた問題で, 前の段からつないだ入力がある段の実験に
    # 添える文 (他は None. 判定はこの段だけで数えたもののため).
    # outcomes は損の差で判定した実験の, 同じ分割の見逃しと空振りの数の文
    # (要点と同じ文. 陽性のクラスが分かる分類で表があるときだけ. 他は None).
    # chain は段に分けた問題の最後の段の実験に並べる, 段をつないだ判定
    # (他の実験は None). unit は判定の文で数えた単位 (表のデータは行,
    # 音声や画像などのファイルは件. 次に試すことの文と評価の表の列の名前を
    # 言い分けるため)
    level: VerdictLevel
    title: str
    text: Optional[str] = None
    chance: Optional[str] = None
    reason: Optional[str] = None
    split: Optional[str] = None
    rows: Optional[int] = None
    p_value: Optional[float] = None
    columns: list[ColumnVerdict] = []
    recorded: bool = True
    measure: Literal["metric", "decision"] = "metric"
    metric_verdict: Optional["Verdict"] = None
    part_note: Optional[str] = None
    outcomes: Optional[str] = None
    chain: Optional[ChainVerdict] = None
    unit: str = "行"


class RunSummary(BaseModel):
    id: str
    name: str
    started_at: str
    status: RunStatus
    epochs: int
    planned_epochs: Optional[int]
    best: Optional[BestValue]
    duration_sec: Optional[float]
    early_stopped_epoch: Optional[int]
    # Early Stopping で止めた理由の入力データ (止めていない実験は None)
    early_stop: Optional[EarlyStop] = None
    diff: dict[str, Any]
    final_metrics: dict[str, Optional[float]]
    progress: Optional[Progress]
    error: Optional[str]
    # 続きから学習するときに trainer.resume_from に書く last.pt の場所
    # (プロジェクトの実験の一覧だけ. 続きから学習できない実験は None)
    resume_from: Optional[str] = None
    # 起動のしかた (source.yaml), 書いていない実験は None
    source: Optional[RunSource] = None
    # テスト用の評価の値と守る指標の判定, evaluations/ の無い実験は None
    evaluations: Optional[RunEvaluations] = None
    # 検証用の値 (best と final_metrics) と学習曲線を数えた, 目的変数の値の
    # 単位. 単位の違う実験どうしでは, 検証用の値を比べられない. 目的変数が
    # 数でないか, 前処理のレシピが分からない実験は None
    target_unit: Optional[ValueUnit] = None
    # 目的変数の種類 (前処理のレシピと問題の設定から分からなければ None.
    # 途中で止めた実験には問題の設定のコピーが無いので, 画面は名前が同じ
    # 実験を合わせて見る)
    target_kind: Optional[TargetKind] = None
    # 使ったモデルの定義の名前, 定義の場所の記録が無い実験は None
    model: Optional[RunModel] = None
    # 学習に使った入力の列と前処理の手順, 読めない実験は None
    inputs: Optional[RunInputs] = None
    # 単純な答えと比べた判定 (完了した実験だけ. 他と, 判定を求めない応答は
    # None)
    verdict: Optional[Verdict] = None


class LogEntry(BaseModel):
    time: Optional[str]
    level: Optional[str]
    message: str


class EnvSection(BaseModel):
    title: str
    items: dict[str, str]


class RunFile(BaseModel):
    path: str
    size: int
    kind: FileKind
    # ファイルを返す API で返すか (方策パッケージの重みは返さない)
    downloadable: bool = True


class ModelParam(BaseModel):
    # ML-Found の model_summary.csv の 1 行 (パラメータかバッファ)
    name: str
    kind: str
    module: str
    shape: str
    dtype: str
    numel: int
    requires_grad: bool
    # 重みを共有している場合は, 最初の名前
    same_as: str = ""


class OptimizerInfo(BaseModel):
    # ML-Found の run.json の optimizers の 1 つ (名前付きの場合は名前と
    # 担当する部分, 1 つの Optimizer の場合は None)
    name: Optional[str] = None
    optimizer: str
    modules: Optional[list[str]] = None
    scheduler: Optional[str] = None
    # Scheduler の主な引数 (ML-Found の docs/FORMAT.md の「Scheduler の
    # 引数」. 値は数, 文字, 真偽値, null とそれらの並びと辞書). 使わない
    # 場合と, 書かないバージョンの ML-Found の実験と辞書でない場合は None
    scheduler_params: Optional[dict[str, Any]] = None


class RunDetail(RunSummary):
    # 実験のディレクトリの場所 (次の段階で使うときにコピーする)
    path: Optional[str] = None
    config: dict[str, Any]
    seed: Optional[int]
    device: Optional[str]
    parameter_count: Optional[int]
    model_structure: Optional[str]
    optimizer: Optional[str]
    scheduler: Optional[str]
    env: list[EnvSection]
    packages: dict[str, str]
    files: list[RunFile]
    has_git_diff: bool
    # final_model.pt の重み (best, last, エポックの途中で止めて戻せなかった
    # partial, 学習しても良くならず, 学習を始めた解に戻した begin). run.json が
    # 無い実験は None
    final_weights: Optional[
        Literal["best", "last", "partial", "begin"]
    ] = None
    # パラメータとバッファの一覧 (model_summary.csv, 多い場合は先頭だけ) と
    # 全体の行数, ファイルが無い実験は None
    model_summary: Optional[list[ModelParam]] = None
    model_summary_rows: Optional[int] = None
    # Optimizer ごとの名前, クラス, 担当する部分, Scheduler (run.json の
    # optimizers), 書いていない実験は None
    optimizers: Optional[list[OptimizerInfo]] = None
    # 監視する指標 (ベストモデルを選ばない実験でも最後の値を出すため)
    monitor: Optional[str] = None
    # 読めなかったファイルなど, 表示の値が確かでない理由 (画面に注意として出す)
    notices: list[str] = []


class LrPoint(BaseModel):
    # エポックの軸の上の位置 (エポック e の更新を e から e + 1 の間に等間隔)
    x: float
    lr: Optional[float]


class History(BaseModel):
    columns: list[str]
    rows: list[dict[str, Optional[float]]]
    # step ごとに学習率を変えた実験の, 更新ごとの学習率 (lr_steps.csv の lr)
    lr_steps: list[LrPoint] = []
    # 複数の Optimizer の実験の, 列 (lr_<名前>) ごとの更新ごとの学習率
    named_lr_steps: dict[str, list[LrPoint]] = {}
    # 学習曲線の横軸に使える列 (epoch と, 名前に / が無く学習率でない,
    # エポックごとに増え続ける列. 環境のステップ数や見たサンプルの数など)
    x_columns: list[str] = []


# 分析に使う config の値 (入れ子は . でつないだ項目, 配列は JSON の文字列)
ParamValue = Union[bool, float, str, None]


class RunParams(BaseModel):
    id: str
    name: str
    started_at: str
    status: RunStatus
    best: Optional[BestValue]
    final_metrics: dict[str, Optional[float]]
    params: dict[str, ParamValue]
    # 一覧と比較の評価の値 (テスト用と全ての行の 1 行の表の数の列. 向きと
    # 比べる相手も一覧と同じ). evaluations/ の無い実験は空
    evaluations: list[EvaluationValue] = []
    # 目的変数の種類と, 検証用の値と評価の値の単位 (一覧の target_kind,
    # target_unit, value_unit)
    target_kind: Optional[TargetKind] = None
    target_unit: Optional[ValueUnit] = None
    value_unit: Optional[ValueUnit] = None


class TaskOrigin(BaseModel):
    # 正解の出どころ (ML-Found の task.yaml の target.origin). type は
    # process, annotation, measurement, synthetic, environment, self,
    # none, unknown のどれか
    type: str
    name: Optional[str] = None
    settings: Any = None


class RunLink(BaseModel):
    # ダッシュボードの実験の詳細へのつなぎ
    project_id: str
    run_id: str


class RunTask(BaseModel):
    # 何の実験か (ML-Found の task.yaml). 分からない値は None
    format_version: int
    # 知っているバージョンより新しい task.yaml (正解の出どころは unknown に
    # 置き換え)
    newer_version: bool = False
    role: Optional[str] = None
    output: Optional[str] = None
    what: Optional[str] = None
    target_kind: Optional[str] = None
    origin: TaskOrigin
    # 指標が何との一致かの説明 (ML-Found の describe_origin)
    origin_note: str
    method: Optional[str] = None
    base_experiment: Optional[str] = None
    base_weights: Optional[str] = None
    # 元にした実験が登録したプロジェクトにある場合のつなぎ
    base_run: Optional[RunLink] = None
    dataset_name: Optional[str] = None
    dataset_path: Optional[str] = None


# 評価の表の値 (nan と無限大は null)
CellValue = Union[bool, int, float, str, None]


class Evaluation(BaseModel):
    # データ全体の評価 (ML-Found の evaluations/<名前>.json)
    name: str
    split: Optional[str] = None
    kind: str
    x: Optional[str] = None
    columns: list[str]
    rows: list[dict[str, CellValue]]
    description: Optional[str] = None
    baseline: Optional[str] = None
    guard: bool = False
    # 列ごとの指標の向き (評価の better を同じ指標の列に広げたもの.
    # 書いていない列は無い)
    better: dict[str, Better] = {}
    epoch: Optional[int] = None
    created_at: Optional[str] = None
    # 画面の見出し (式を組み立てた実験の, 使う値の名前. 無ければ None)
    title: Optional[str] = None
    # 曲線の描き方. points なら点を線で結ばない. None なら線で結ぶ
    draw: Optional[Literal["points"]] = None
    # 行が多く, 先頭だけを返した場合の全体の行数
    total_rows: int


class SampleClass(BaseModel):
    # 領域の見本の番号の表の 1 行 (ML-Found の samples/index.json の
    # classes). color は PNG での色 (#rrggbb)
    id: int
    name: Optional[str] = None
    color: str


class Sample(BaseModel):
    # 見本の出力 (ML-Found の samples/index.json の 1 項目.
    # samples/ の直下の番号付きの画像は, 画像の推移で見るので含めない)
    name: str
    # エポック, 学習の後は None
    epoch: Optional[int] = None
    kind: str
    # 実験のディレクトリからの相対パス (samples/<名前>/epoch_0005.png など)
    path: str
    size: int
    split: Optional[str] = None
    caption: Optional[str] = None
    created_at: Optional[str] = None
    # 領域の見本の凡例 (mask だけ. 無ければ None)
    classes: Optional[list[SampleClass]] = None
    # 知っているバージョンより新しい見本の一覧の項目か (値の決まりを読まない)
    newer_version: bool = False
    # 画面の見出し (式を組み立てた実験の, 使う値の名前. 無ければ None)
    title: Optional[str] = None
    # 大きすぎるので, 表に始めの件だけを残したか (書いていなければ None)
    partial: Optional[bool] = None


class SampleCloud(BaseModel):
    # 点群の見本の点 (間引いた点. 元の座標とファイルのままの座標は同じ順)
    vertices: int
    # ファイルのままの座標 (正規化した学習では正規化した座標)
    points: list[list[float]]
    # ML-Found の original_coordinates で戻した元の座標. 値の決まりに
    # scale も shift も無い場合と, 戻せない場合は None
    original: Optional[list[list[float]]] = None
    # 座標の単位 (値の決まりの units. 無ければ None)
    units: Optional[str] = None
    # 元の座標に戻せない理由 (戻せた場合と, 戻す必要が無い場合は None)
    reason: Optional[str] = None


# 要素ごとの範囲 (null は制限なし)
Bounds = list[Optional[float]]


class PolicySpace(BaseModel):
    # 観測か行動の空間 (ML-Found の policy.json の空間). type は discrete か
    # box
    type: str
    n: Optional[int] = None
    start: Optional[int] = None
    shape: Optional[list[int]] = None
    low: Optional[Bounds] = None
    high: Optional[Bounds] = None


class PolicyFallback(BaseModel):
    # 外れたときの動き. kind は stop, handover, action のどれか. action は
    # discrete では番号, box では数のリスト
    kind: str
    action: Union[int, list[float], None] = None


class PolicyGuards(BaseModel):
    # 守り (ML-Found の policy.json の guards). null は制限なし
    action_low: Optional[Bounds] = None
    action_high: Optional[Bounds] = None
    allowed_actions: Optional[list[int]] = None
    observation_low: Optional[Bounds] = None
    observation_high: Optional[Bounds] = None
    fallback: PolicyFallback


# 重みの sha256 の確認 (match は一致, mismatch は違う, missing は重みが
# 無いかシンボリックリンク)
WeightsStatus = Literal["match", "mismatch", "missing"]


class RunPolicy(BaseModel):
    # 方策パッケージ (ML-Found の policy/policy.json). 読めない場合は error
    # だけを持ち, 守りを読み違えないように中身を出さない
    path: str
    error: Optional[str] = None
    format_version: Optional[int] = None
    head: Optional[str] = None
    observation_space: Optional[PolicySpace] = None
    action_space: Optional[PolicySpace] = None
    guards: Optional[PolicyGuards] = None
    weights: Optional[str] = None
    weights_sha256: Optional[str] = None
    weights_status: Optional[WeightsStatus] = None
    weights_size: Optional[int] = None
    model_class: Optional[str] = None
    created_at: Optional[str] = None
    metadata: dict[str, Any] = {}


# 守り付きの評価のエピソードの終わり方 (ML-Found の evaluate_policy の end.
# other は知らない値と値の無い行)
PolicyEnd = Literal[
    "terminated", "truncated", "max_steps", "stop", "handover", "other"
]


class PolicyEndShare(BaseModel):
    # 終わり方ごとのエピソードの数と割合 (エピソードが無ければ ratio は None)
    end: PolicyEnd
    count: int
    ratio: Optional[float] = None


class PolicyOutcome(BaseModel):
    # 守り付きの評価 (ML-Found の evaluate_policy の行を save_evaluation で
    # 残した表) の全ての行から数えた, 終わり方ごとの割合と, 守りが止めたか
    # 元の制御に戻した (end が stop か handover の) エピソードの割合
    name: str
    split: Optional[str] = None
    description: Optional[str] = None
    epoch: Optional[int] = None
    episodes: int
    ends: list[PolicyEndShare]
    guarded: int
    guarded_ratio: Optional[float] = None


class TrajectoryInfo(BaseModel):
    # 評価の軌跡の表 (ML-Found の trajectories/<名前>.csv) と説明の主な
    # 項目. reason は方策の見積もりに使えない理由 (使えれば None)
    name: str
    file: str
    has_info: bool
    format_version: Optional[int] = None
    source: Optional[str] = None
    env: Optional[str] = None
    epoch: Optional[int] = None
    description: Optional[str] = None
    episodes: Optional[int] = None
    rows: Optional[int] = None
    complete: Optional[bool] = None
    with_action_prob: Optional[bool] = None
    action_space: Optional[dict[str, Any]] = None
    reason: Optional[str] = None
    # 知っているバージョンより新しい説明の通知
    notice: Optional[str] = None


# 見積もる方策の形 (一様, 記録で最も多い行動の ε-greedy)
TargetPolicy = Literal["uniform", "epsilon_greedy"]


class PolicyEstimate(BaseModel):
    # 記録した軌跡からの方策の見積もり (ML-Found の estimate_policy_value
    # の結果と, 見積もった方策)
    name: str
    policy: TargetPolicy
    epsilon: float
    gamma: float
    # 行動の空間 [action_start, action_start + action_count) と, ε-greedy
    # の最も確率の高い行動 (記録で最も多い行動. 一様では None)
    action_start: int
    action_count: int
    best_action: Optional[int] = None
    value: Optional[float] = None
    ordinary: Optional[float] = None
    per_decision: Optional[float] = None
    behavior_value: Optional[float] = None
    episodes: int
    steps: int
    effective_sample_size: float
    max_weight_share: Optional[float] = None
    zero_weight_episodes: int
    underflow_episodes: int
    # 有効なサンプルの数がエピソードの数に比べて少なく, 見積もりが当て
    # にならないか (ML-Found の low_ess)
    low_ess: bool
    notes: list[str] = []


class ProblemRun(RunSummary):
    # 問題の段の学習のプロジェクトにある実験の概要 (判定 verdict は
    # RunSummary が持つ. 完了した実験だけ)
    pass


class ProblemRuns(BaseModel):
    # 問題と段の学習のプロジェクトにある実験. part は使った段の名前 (段が
    # 1 つの問題は None), project_path は記録した場所 (開けなければ None),
    # project_id は登録した ID (登録していなければ None), reason は学習の
    # プロジェクトを開けない理由, runs は新しい順の実験 (limit まで), total
    # は全ての実験の数
    problem_id: str
    part: Optional[str] = None
    project_path: Optional[str] = None
    project_id: Optional[str] = None
    reason: Optional[str] = None
    runs: list[ProblemRun] = []
    total: int = 0


class RunBrief(BaseModel):
    # 実験の結果を問題の言葉で書いたもの (実験にコピーした problem.yaml
    # から). title は見出し (予測すること), problem は問題の名前, part は
    # 段の名前, lines は要点の文 (当たり, 見逃し, 空振りや列ごとのずれ)
    title: Optional[str] = None
    problem: Optional[str] = None
    part: Optional[str] = None
    lines: list[str] = []


class ClassChoice(BaseModel):
    # 当たりにしたいクラスごとの, この実験の数の読み方と次にすること
    title: str
    text: str


class ClassNote(BaseModel):
    # 番号に変えて学習した実験で, 問題の答えと違うクラスを当たりとして数えた
    # ことの知らせ. title は数えたクラス, reason は起きたことの文. どちらの
    # クラスを当たりにしたいのかは分からないので, 次にすることは choices に
    # 分けて書く
    title: str
    reason: str
    choices: list[ClassChoice]


# 比べる相手を上回ったと言うのに, 比べ終えていないもの
Unfinished = Literal["evaluations", "payoff", "no_prediction", "current"]


class RunResults(BaseModel):
    # 実験の任意のファイル (task.yaml, evaluations/, samples/,
    # policy/policy.json, trajectories/). 無い実験は None と空のリスト
    task: Optional[RunTask] = None
    evaluations: list[Evaluation] = []
    samples: list[Sample] = []
    policy: Optional[RunPolicy] = None
    # 守り付きの評価の割合 (評価の並びと同じ順. 無ければ空)
    policy_outcomes: list[PolicyOutcome] = []
    # 評価の軌跡の表 (trajectories/. 名前の順. 無ければ空)
    trajectories: list[TrajectoryInfo] = []
    # 結果の良し悪しの判定 (evaluations/trivial_<分割>.json から. 無ければ
    # 判定できない)
    verdict: Optional[Verdict] = None
    # 比べ終えていないもの (無ければ None). 学習の後の評価 (evaluations),
    # 問題の設定で答えた損得 (payoff), 予測を使わずに決める場合
    # (no_prediction. 損得を列の名前で書いた前の実験), 今のやり方 (current).
    # 判定が緑でない理由がモデルの良し悪しではないので, 画面は別のモデルや
    # データではなく, 比べ終えることを先に勧める
    unfinished: Optional[Unfinished] = None
    # 式を組み立てて学習したか, 計算した実験か. 比べる相手やデータの列を持た
    # ないことがあるので, 画面は判定が黄のときの文と次に試すことを替える
    composed: bool = False
    # そのうち, 学習用のデータでモデルを学習した実験か. 覚えすぎ (過学習) を抑
    # える案は, 式だけで決まる課題や, 値だけを求める課題には合わないため
    composed_on_data: bool = False
    # 結果を問題の言葉で書いたもの (問題の設定のコピーが無ければ None)
    brief: Optional[RunBrief] = None
    # 問題の答えと違うクラスを当たりとして数えたことの知らせ (同じか, 分から
    # なければ None)
    class_note: Optional[ClassNote] = None
    # 指標の意味の文のうち, 実験にコピーした問題の設定に合う文 (キーは
    # 指標の名前. loss のように役割で意味の違う指標を, その実験の役割の
    # 文で読むため. コピーが無ければ空で, 画面は /api/names の共通の文を
    # 使う)
    metric_notes: dict[str, str] = {}
    # 読めなかったファイルなど (画面に注意として出す)
    notices: list[str] = []


class RequirementCheck(BaseModel):
    # 確認の方法ごとの結果 (ML-Found の describe_requirements の checks). kind
    # は module, command, function のどれか. 確かめていない場合 ok は None
    kind: str
    name: str
    ok: Optional[bool] = None
    error: Optional[str] = None
    # 入っているバージョンとバージョンの下限 (module の確認の方法.
    # 書かないバージョンの ML-Found と無いか読めない場合は None). ok が False
    # で両方ある場合はバージョンが古い
    version: Optional[str] = None
    min_version: Optional[str] = None


class RequirementInstall(BaseModel):
    # 入れ方. kind は pip か guide. url は http か https のものだけ
    kind: str
    extra: Optional[str] = None
    packages: list[str] = []
    url: Optional[str] = None
    command: Optional[str] = None
    extra_command: Optional[str] = None


class Requirement(BaseModel):
    # 1 つの機能の要るもの, 入っているか, 入れ方. 確かめられない場合
    # available は None
    name: str
    description: str
    checks: list[RequirementCheck]
    match: str
    available: Optional[bool] = None
    install: RequirementInstall
    note: Optional[str] = None


class InstalledLibrary(BaseModel):
    # プロジェクトの Python に入っている自前のライブラリ (ML-Found と段階の
    # ライブラリ) の, pip で入れるときの名前と, 入れたコミット (分からなければ
    # None). from_git は git の URL から入れたものか (False はフォルダから
    # 入れたものなど, ユーザーが自分で入れたもの). complete は入れ終えて
    # いるか (False は入れている途中で止まったもの)
    name: str
    commit: Optional[str] = None
    from_git: bool = False
    complete: bool = True


class RequirementReport(BaseModel):
    # プロジェクトの Python で確かめた, 登録簿の全ての機能
    python: str
    checked_at: str
    requirements: list[Requirement] = []
    # 入っている自前のライブラリ
    libraries: list[InstalledLibrary] = []
    # 確かめられなかった理由 (Python が動かない, ML-Found に
    # describe_requirements が無いなど)
    error: Optional[str] = None
    # ML-Found の describe_requirements を読み込めたか (Python が動かない
    # 場合などは None)
    ml_found: Optional[bool] = None


class RequiresStatus(BaseModel):
    # config の requires に書いた機能と, 足りないもの
    requires: list[str] = []
    missing: list[Requirement] = []
    # 登録簿に無い名前 (確かめられないので起動は止めない)
    unknown: list[str] = []
    # 登録簿にあるが, 入っているかを確かめられなかった名前
    unchecked: list[str] = []
    # requires の書き方のエラー (起動を止める)
    error: Optional[str] = None
    # 確かめられなかった理由 (起動は止めない)
    check_error: Optional[str] = None
    # 確かめた Python
    python: Optional[str] = None


class PublicModel(BaseModel):
    # 学習で使う公開のモデル (Hugging Face) の名前と, 重みがこの PC にあるか
    name: str
    kept: bool
    # 重みの大きさ (バイト). 分からなければ None
    size_bytes: Optional[int] = None
    # Hugging Face から読めなかった理由 (読めたか, この PC にあれば None)
    error: Optional[str] = None
    # 配布元で利用の申請が要るか
    gated: bool = False


class LanguageBundle(BaseModel):
    # 学習の終わりに, 調整した言語モデルの推論パッケージを作るか
    wanted: bool
    # 学習を 1 回終えるごとに使う容量 (写す重みの大きさの合計. 分からなければ
    # None)
    size_bytes: Optional[int] = None


class PublicModels(BaseModel):
    models: list[PublicModel] = []
    # 言語モデルを調整しない学習では None
    bundle: Optional[LanguageBundle] = None


class ConfigPath(BaseModel):
    # config に書いたパスと, プロジェクトから辿った先があるか. 書いて
    # いない場合 value と path と exists は None
    key: str
    value: Optional[str] = None
    path: Optional[str] = None
    exists: Optional[bool] = None
    # 値の参照 (${...}) を解決できないなどの読めない理由
    error: Optional[str] = None


EnvironmentJobStatus = Literal[
    "running", "succeeded", "failed", "interrupted"
]


class EnvironmentJob(BaseModel):
    # 環境を作るか足りないものを入れるジョブ. interrupted はダッシュボード
    # を起動し直して, 終わりを見届けられなかったもの
    project_id: str
    status: EnvironmentJobStatus
    started_at: str
    finished_at: Optional[str] = None
    return_code: Optional[int] = None
    # 順に動かすコマンド (引数のリスト)
    commands: list[list[str]] = []
    # 出力の末尾
    output: str = ""
    # 終わった後に起動するもの (job は学習, batch は候補のまとまり. 無ければ
    # None). 画面を離れても, 押した「学習を開始」を続けるため
    then_kind: Optional[Literal["job", "batch"]] = None
    # 終わった後に起動したジョブかまとまりの ID
    then_id: Optional[str] = None
    # 終わった後に起動できなかった理由
    then_error: Optional[str] = None


class ModelShapeCheck(BaseModel):
    # 列の予測のプロジェクトで, モデルの定義の入力と出力の形をデータセット
    # と比べた結果. checked が False は確認していないこと (理由は note)
    checked: bool
    # 合わない所の直し方の文 (空なら合っている)
    findings: list[str] = []
    # 確認していない理由か, 一部を確認していない通知
    note: Optional[str] = None


class LibraryDifference(BaseModel):
    # 学習の環境に入っている自前のライブラリのうち, このアプリと違う
    # バージョンのもの. name は画面に出す名前, installed は入っている
    # コミット (分からなければ None), wanted はこのアプリのコミット.
    # action は, replace (入れ直す. installed が None なら, 入れている途中で
    # 止まったもの), keep (違うが, ユーザーが用意したものなので入れ直さない),
    # unknown (どのバージョンかが分からないので, そのまま使う)
    name: str
    installed: Optional[str] = None
    wanted: str
    action: Literal["replace", "keep", "unknown"]


class ProjectReadiness(BaseModel):
    # 学習の準備. データセット, モデルの定義, 学習に使う Python の環境
    dataset: ConfigPath
    # データを使わないプロジェクトか (書いた式だけで学習し, 既定の学習の設定に
    # データの項目が無い). 書き忘れと区別し, 足りないものとして出さないため
    dataset_unused: bool = False
    # config に model.spec が無い場合は None
    model_spec: Optional[ConfigPath] = None
    # config の model.placeholder が true か (定義のファイルが無くても仮の
    # モデルで学習できるプロジェクト. model.spec が無い場合は False)
    model_placeholder: bool = False
    # 列の予測のプロジェクトで, 定義の形をデータセットと比べた結果 (対象外
    # のプロジェクトと, 定義かデータセットが無い場合は None)
    model_shape: Optional[ModelShapeCheck] = None
    # 学習に使う Python (登録したもの) と, 確認と入れる先の Python
    python: str
    target_python: str
    # 入れる先がプロジェクトの .venv か (False はユーザーが選んだ他の環境)
    managed: bool
    # 入れる先の Python があるか
    environment_exists: bool
    # 入れる先の Python で ML-Found を読み込めるか (確かめられない場合は
    # None)
    ml_found: Optional[bool] = None
    # default の config の requires と, 足りない機能 (バージョンが古いものも)
    requires: list[str] = []
    missing: list[str] = []
    # 足りない機能のうちバージョンが古いものの, 入っているバージョンと下限の
    # 説明 (例: {"rl": "gymnasium 0.29.1, 1.0 以上が必要"})
    old_versions: dict[str, str] = {}
    # pip で入らないので, ユーザーが公式の手順で入れる機能
    manual: list[Requirement] = []
    # 登録簿に無い名前 (入れられないので確かめない)
    unknown: list[str] = []
    # 環境の ML-Found が古いバージョンで, 登録簿に無いので確かめられない名前
    outdated: list[str] = []
    # 入っている自前のライブラリのうち, このアプリと違うバージョンのもの
    libraries: list[LibraryDifference] = []
    # requires の書き方のエラー
    requires_error: Optional[str] = None
    # 入っているかを確かめられなかった理由
    check_error: Optional[str] = None
    # ボタンで動かすコマンド (空なら入れるものが無い)
    installer: Literal["uv", "venv"]
    commands: list[list[str]] = []
    # 入れ終えたら (入れるものが無ければすぐに), 学習に使う Python を
    # プロジェクトの .venv に付け替えるか
    switch_python: bool = False
    # 「学習を開始」を押したときに, 環境を作るか入れてから学習を始めるか
    # (False なら, 押すとすぐに学習を始める)
    prepares: bool = False
    # 全てがそろっているか
    ready: bool
    # 最後の環境のジョブ
    job: Optional[EnvironmentJob] = None


class OwnedCount(BaseModel):
    # 問題と一緒に消える物の, 画面に出す名前と数
    label: str
    count: int


class OwnedKept(BaseModel):
    # 問題を消しても残る物の, 画面に出す名前と数と残る理由の文
    label: str
    count: int
    reason: str


class OwnedSummary(BaseModel):
    # 問題につながる物のうち, 消える物と残る物. busy は途中の処理があって
    # 消せない理由の文 (無ければ None)
    remove: list[OwnedCount] = []
    keep: list[OwnedKept] = []
    busy: Optional[str] = None
