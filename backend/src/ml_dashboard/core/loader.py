import importlib
import threading

# ML-Found のモジュールを初めて読み込むときの排他
# ML-Found のモジュールは互いに読み込み合うので, 別々のスレッドの要求が
# 同時に違うモジュールから読み込むと, Python の読み込みのロックが互いを
# 待つ状態を検出してエラー (_DeadlockError)
ML_FOUND_IMPORT_LOCK = threading.Lock()

# 初めて使うときに全てを読み込む ML-Found のパッケージ (上から順に. 強化
# 学習の ml_found.rl は追加の依存が要るので, 使う所で読む)
ML_FOUND_PACKAGES = (
    "ml_found", "ml_found.config", "ml_found.experiment", "ml_found.training",
    "ml_found.utils"
)


def import_ml_found() -> None:
    """
    ML-Found のパッケージを 1 つのスレッドから読み込む関数

    PyTorch も読み込むので, 起動時ではなく初めて使うときに読み込む.
    読み込んだ後は sys.modules から取り出すだけなので, 関数の中の
    import は待たずに済む

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # パッケージの最上位から, 公開の名前を全て決まった順で読み込み
    # (パッケージは名前を初めて使うときに中のモジュールを読むため)
    with ML_FOUND_IMPORT_LOCK:
        for name in ML_FOUND_PACKAGES:
            package = importlib.import_module(name)
            for attribute in package.__all__:
                getattr(package, attribute)


def skip_reasons() -> dict[str, str]:
    """
    モデルの定義をコピーしなかった理由の文 (ML-Found の SKIP_REASONS) を返す
    関数

    ML-Found の中でこの表を持つモジュールは PyTorch を読まないので, 画面が
    起動してすぐに読んでも, 起動が遅くならない. 読み込みは他の ML-Found の
    読み込みと同じ排他の中で行う

    Parameters
    ----------
    None

    Returns
    ----------
    reasons: dict[str, str]
        source.yaml の model_spec の status (copied を除く) から文への辞書
    """
    with ML_FOUND_IMPORT_LOCK:
        experiment = importlib.import_module("ml_found.experiment")
        reasons = dict(experiment.SKIP_REASONS)

    return reasons


def optim_param_names() -> tuple[dict[str, str], dict[str, str]]:
    """
    Optimizer と Scheduler の引数の画面の名前 (ML-Found の
    OPTIMIZER_PARAM_NAMES と SCHEDULER_PARAM_NAMES) を返す関数

    ML-Found の中でこの表を持つモジュールは PyTorch を読まないので, 画面が
    起動してすぐに読んでも, 起動が遅くならない. 読み込みは他の ML-Found の
    読み込みと同じ排他の中で行う

    Parameters
    ----------
    None

    Returns
    ----------
    optimizer: dict[str, str]
        Optimizer の引数の名前から画面の名前への辞書
    scheduler: dict[str, str]
        Scheduler の引数の名前から画面の名前への辞書
    """
    with ML_FOUND_IMPORT_LOCK:
        training = importlib.import_module("ml_found.training")
        optimizer = dict(training.OPTIMIZER_PARAM_NAMES)
        scheduler = dict(training.SCHEDULER_PARAM_NAMES)

    return optimizer, scheduler
