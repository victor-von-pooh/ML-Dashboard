import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { parse } from 'yaml'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ClassSpec, ParamSpec, RunSummary } from '../../api/client'
import {
  ClassSection,
  ConfigForm,
  DeviceField,
  IntegerField,
  ParamField,
  PrecisionField,
  ResumeField,
} from './ConfigForm'

/** 引数の仕様 (既定の値だけを変える) */
function param(name: string, value: unknown): ParamSpec {
  return {
    name,
    kind: 'float',
    default: value,
    required: false,
    advanced: false,
    description: '',
    minimum: null,
    maximum: null,
    exclusive_minimum: false,
    exclusive_maximum: false,
  }
}

/** 欄の書き換えを YAML の文字に重ねて, 最後の文字を返せるようにする */
function setup(text: string, config: Record<string, unknown>) {
  const state = { text }
  const onEdit = (change: (current: string) => string) => {
    state.text = change(state.text)
  }
  const view = render(
    <IntegerField
      label="検証の間隔"
      path="trainer.valid_every_n_epochs"
      config={config}
      disabled={false}
      onEdit={onEdit}
      hint="この値で割り切れるエポックと予定の最後のエポックだけ検証"
    />,
  )
  return { state, view, onEdit }
}

describe('IntegerField (検証の間隔)', () => {
  it('config の値を出し, 確定した整数を YAML に書き込む', () => {
    const { state } = setup('trainer:\n  epochs: 7\n', { trainer: { valid_every_n_epochs: 1 } })
    const input = screen.getByLabelText('検証の間隔')
    expect(input).toHaveValue(1)
    expect(input).toHaveAccessibleDescription(
      'この値で割り切れるエポックと予定の最後のエポックだけ検証',
    )
    fireEvent.change(input, { target: { value: '3' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(parse(state.text)).toEqual({ trainer: { epochs: 7, valid_every_n_epochs: 3 } })
  })

  it.each(['0', '-2', '1.5', ''])('1 以上の整数でない値 (%j) は書き込まず, 理由を出す', (raw) => {
    const before = 'trainer:\n  valid_every_n_epochs: 2\n'
    const { state } = setup(before, { trainer: { valid_every_n_epochs: 2 } })
    const input = screen.getByLabelText('検証の間隔')
    fireEvent.change(input, { target: { value: raw } })
    fireEvent.blur(input)
    expect(state.text).toBe(before)
    expect(input).toHaveAttribute('aria-invalid', 'true')
    expect(screen.getByText('1 以上の整数にしてください')).toBeVisible()
  })

  it('YAML の欄で値が変わると, 欄の値を合わせてエラーの表示を消す', () => {
    const { view, onEdit } = setup('', { trainer: { valid_every_n_epochs: 2 } })
    const input = screen.getByLabelText('検証の間隔')
    fireEvent.change(input, { target: { value: '0' } })
    fireEvent.blur(input)
    expect(screen.getByText('1 以上の整数にしてください')).toBeVisible()
    view.rerender(
      <IntegerField
        label="検証の間隔"
        path="trainer.valid_every_n_epochs"
        config={{ trainer: { valid_every_n_epochs: 5 } }}
        disabled={false}
        onEdit={onEdit}
      />,
    )
    expect(screen.getByLabelText('検証の間隔')).toHaveValue(5)
    expect(screen.queryByText('1 以上の整数にしてください')).toBeNull()
  })

  it('同じ値を確定しても YAML は書き換えない', () => {
    const before = 'trainer:\n  valid_every_n_epochs: 4 # コメント\n'
    const { state } = setup(before, { trainer: { valid_every_n_epochs: 4 } })
    const input = screen.getByLabelText('検証の間隔')
    fireEvent.blur(input)
    expect(state.text).toBe(before)
  })

  it('書いたままの値の参照 (環境変数など) を文字のまま出し, 整数で書き換えられる', () => {
    const before = 'trainer:\n  valid_every_n_epochs: ${oc.env:EVERY}\n'
    const { state } = setup(before, { trainer: { valid_every_n_epochs: '${oc.env:EVERY}' } })
    const input = screen.getByLabelText('検証の間隔')
    expect(input).toHaveValue('${oc.env:EVERY}')
    fireEvent.blur(input)
    expect(state.text).toBe(before)
    expect(input).toHaveAttribute('aria-invalid', 'false')
    fireEvent.change(input, { target: { value: '2' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(parse(state.text)).toEqual({ trainer: { valid_every_n_epochs: 2 } })
  })
})

describe('PrecisionField (計算の精度)', () => {
  /** 欄の書き換えを YAML の文字に重ねる */
  function renderField(text: string, config: Record<string, unknown>) {
    const state = { text }
    render(
      <PrecisionField
        config={config}
        disabled={false}
        onEdit={(change) => {
          state.text = change(state.text)
        }}
        hint="mps ではメモリを減らすのは勾配の蓄積の方です"
      />,
    )
    return state
  }

  it('config の値を選び, 選び直した値を YAML に書き込む', () => {
    const state = renderField('trainer:\n  epochs: 7\n', { trainer: { precision: 'fp32' } })
    const select = screen.getByLabelText('計算の精度')
    expect(select).toHaveValue('fp32')
    expect(select).toHaveAccessibleDescription('mps ではメモリを減らすのは勾配の蓄積の方です')
    expect(screen.getAllByRole('option').map((option) => option.getAttribute('value'))).toEqual([
      'fp32',
      'bf16',
    ])
    fireEvent.change(select, { target: { value: 'bf16' } })
    expect(parse(state.text)).toEqual({ trainer: { epochs: 7, precision: 'bf16' } })
  })

  it('選べる値の外 (環境変数の参照など) は書いたままの値を選択肢に足す', () => {
    const state = renderField('trainer:\n  precision: ${oc.env:PREC}\n', {
      trainer: { precision: '${oc.env:PREC}' },
    })
    const select = screen.getByLabelText('計算の精度')
    expect(select).toHaveValue('${oc.env:PREC}')
    fireEvent.change(select, { target: { value: 'fp32' } })
    expect(parse(state.text)).toEqual({ trainer: { precision: 'fp32' } })
  })
})

describe('IntegerField (勾配の蓄積回数)', () => {
  it('確定した整数を trainer.accumulate_grad_batches に書き込み, 0 は書き込まない', () => {
    const state = { text: '{}\n' }
    render(
      <IntegerField
        label="勾配の蓄積回数"
        path="trainer.accumulate_grad_batches"
        config={{ trainer: { accumulate_grad_batches: 1 } }}
        disabled={false}
        onEdit={(change) => {
          state.text = change(state.text)
        }}
      />,
    )
    const input = screen.getByLabelText('勾配の蓄積回数')
    expect(input).toHaveValue(1)
    fireEvent.change(input, { target: { value: '0' } })
    fireEvent.blur(input)
    expect(state.text).toBe('{}\n')
    fireEvent.change(input, { target: { value: '4' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(parse(state.text)).toEqual({ trainer: { accumulate_grad_batches: 4 } })
  })
})

describe('DeviceField (デバイス)', () => {
  it('書いていなければ auto を選び, 選び直した値を experiment.device に書き込む', () => {
    const state = { text: 'trainer:\n  epochs: 7\n' }
    render(
      <DeviceField
        config={{ experiment: { device: null } }}
        disabled={false}
        onEdit={(change) => {
          state.text = change(state.text)
        }}
      />,
    )
    const select = screen.getByLabelText('デバイス')
    expect(select).toHaveValue('auto')
    expect(screen.getAllByRole('option').map((option) => option.getAttribute('value'))).toEqual([
      'auto',
      'cuda',
      'mps',
      'cpu',
    ])
    fireEvent.change(select, { target: { value: 'cpu' } })
    expect(parse(state.text)).toEqual({ trainer: { epochs: 7 }, experiment: { device: 'cpu' } })
  })

  it('選択肢に無い値 (cuda:1 など) は書いたままの値を選択肢に足す', () => {
    render(
      <DeviceField
        config={{ experiment: { device: 'cuda:1' } }}
        disabled={false}
        onEdit={() => {}}
      />,
    )
    expect(screen.getByLabelText('デバイス')).toHaveValue('cuda:1')
  })
})

/** 実験の一覧の 1 件 (再開の欄が読む項目だけを変える) */
function runOf(id: string, resume: string | null, status: RunSummary['status']): RunSummary {
  return {
    id,
    name: 'demo',
    started_at: '2026-11-08T10:00:00',
    status,
    epochs: 4,
    planned_epochs: 10,
    best: null,
    duration_sec: null,
    early_stopped_epoch: null,
    diff: {},
    final_metrics: {},
    progress: null,
    error: null,
    resume_from: resume,
  }
}

describe('ResumeField (再開)', () => {
  const completed = runOf('demo/2026-11-08/10-00-00', null, 'completed')
  const runs = [
    runOf('demo/2026-11-08/11-00-00', 'outputs/demo/2026-11-08/11-00-00/last.pt', 'stopped'),
    completed,
  ]

  it('続きから学習できる実験だけを並べ, 選ぶと last.pt の場所を書き, 最初からに戻すと消す', () => {
    const state = { text: 'trainer:\n  epochs: 10\n' }
    const onEdit = (change: (current: string) => string) => {
      state.text = change(state.text)
    }
    const { rerender } = render(
      <ResumeField
        runs={runs}
        loadError={null}
        script="train.py"
        config={{ trainer: { resume_from: null } }}
        disabled={false}
        onEdit={onEdit}
      />,
    )
    const select = screen.getByLabelText('再開')
    expect(select).toHaveValue('')
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual([
      '最初から学習',
      'demo/2026-11-08/11-00-00 (中断、4 / 10 エポック)',
    ])
    expect(select).toHaveAccessibleDescription(/last\.pt から続きを学習/)
    fireEvent.change(select, { target: { value: 'outputs/demo/2026-11-08/11-00-00/last.pt' } })
    expect(parse(state.text)).toEqual({
      trainer: { epochs: 10, resume_from: 'outputs/demo/2026-11-08/11-00-00/last.pt' },
    })

    rerender(
      <ResumeField
        runs={runs}
        loadError={null}
        script="train.py"
        config={{ trainer: { resume_from: 'outputs/demo/2026-11-08/11-00-00/last.pt' } }}
        disabled={false}
        onEdit={onEdit}
      />,
    )
    fireEvent.change(screen.getByLabelText('再開'), { target: { value: '' } })
    expect(parse(state.text)).toEqual({ trainer: { epochs: 10 } })
  })

  it('別のスクリプトの実験は並べず, スクリプトの分からない実験は並べる', () => {
    const other = {
      ...runOf('demo/2026-11-08/12-00-00', 'outputs/demo/2026-11-08/12-00-00/last.pt', 'failed'),
      source: { script: 'train_hf.py' },
    }
    const own = {
      ...runOf('demo/2026-11-08/13-00-00', 'outputs/demo/2026-11-08/13-00-00/last.pt', 'unknown'),
      source: { script: 'train.py' },
    }
    render(
      <ResumeField
        runs={[own, other, ...runs]}
        loadError={null}
        script="train.py"
        config={{ trainer: { resume_from: null } }}
        disabled={false}
        onEdit={() => {}}
      />,
    )
    expect(screen.getAllByRole('option').map((option) => option.getAttribute('value'))).toEqual([
      '',
      'outputs/demo/2026-11-08/13-00-00/last.pt',
      'outputs/demo/2026-11-08/11-00-00/last.pt',
    ])
  })

  it('一覧に無い場所を書いていれば, 書いたままの値を選択肢に足す', () => {
    render(
      <ResumeField
        runs={runs}
        loadError={null}
        script="train.py"
        config={{ trainer: { resume_from: 'old/last.pt' } }}
        disabled={false}
        onEdit={() => {}}
      />,
    )
    expect(screen.getByLabelText('再開')).toHaveValue('old/last.pt')
  })

  it('続きから学習できる実験が無ければ, その旨を欄の下に出す', () => {
    render(
      <ResumeField
        runs={[completed]}
        loadError={null}
        script="train.py"
        config={{ trainer: { resume_from: null } }}
        disabled={false}
        onEdit={() => {}}
      />,
    )
    expect(screen.getByLabelText('再開')).toHaveAccessibleDescription(
      /続きから学習できる実験はありません/,
    )
  })
})

describe('ParamField と ClassSection の値の無い表示', () => {
  it('既定が null の引数は, 薄い「-」に加えて既定のままになることを欄の説明で出す', () => {
    render(<ParamField spec={param('eta_min', null)} value={null} onChange={() => {}} />)
    const input = screen.getByLabelText('eta_min')
    expect(input).toHaveAttribute('placeholder', '-')
    expect(input).toHaveAccessibleDescription(
      '既定の値はありません (空のままなら書き込まず、既定のままにします)',
    )
  })

  it('既定のある引数には既定の値を薄く出し, 既定が無い旨は出さない', () => {
    render(<ParamField spec={param('lr', 0.001)} value={null} onChange={() => {}} />)
    const input = screen.getByLabelText('lr')
    expect(input).toHaveAttribute('placeholder', '0.001')
    expect(input).not.toHaveAccessibleDescription(/既定の値はありません/)
  })

  it('Scheduler の「-」の選択肢は, 使わないことを欄の下の説明で出す', () => {
    const specs: ClassSpec[] = [
      { name: 'StepLR', description: '', params: [], supported: true, note: '' },
    ]
    render(
      <ClassSection
        title="Scheduler"
        section="scheduler"
        kind="scheduler"
        specs={specs}
        config={{ scheduler: { name: null } }}
        allowNone
        disabled={false}
        onEdit={() => {}}
      />,
    )
    const select = screen.getByRole('combobox', { name: 'Scheduler' })
    expect(select).toHaveValue('')
    expect(within(select).getByRole('option', { selected: true })).toHaveTextContent('-')
    expect(select).toHaveAccessibleDescription(
      '「-」は Scheduler を使いません (学習率を途中で変えません)',
    )
  })

  it('Optimizer の欄には「-」の選択肢と説明を出さない', () => {
    const specs: ClassSpec[] = [
      { name: 'Adam', description: '', params: [], supported: true, note: '' },
    ]
    render(
      <ClassSection
        title="Optimizer"
        section="optimizer"
        kind="optimizer"
        specs={specs}
        config={{ optimizer: { name: 'Adam' } }}
        allowNone={false}
        disabled={false}
        onEdit={() => {}}
      />,
    )
    const select = screen.getByRole('combobox', { name: 'Optimizer' })
    expect(within(select).queryByRole('option', { name: '-' })).toBeNull()
    expect(select).not.toHaveAccessibleDescription(/使いません/)
  })
})

describe('ConfigForm (バッチサイズと再開の欄)', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  function json(body: unknown, status = 200) {
    return new Response(JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    })
  }

  /** 登録簿, 確認, 実験の一覧, 問題の設定を返す fetch. 一覧は失敗させられる */
  function stub(config: Record<string, unknown>, runsFail: boolean) {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        const path = String(url)
        if (path.includes('/registry')) return json({ optimizers: [], schedulers: [] })
        if (path.includes('/validate')) {
          return json({ ok: true, error: null, diff: {}, config, warnings: [], notes: [] })
        }
        if (path.includes('/runs')) {
          return runsFail ? json({ detail: '一覧を読めません' }, 500) : json([])
        }
        return json({ root: '/home/problems', problems: [], error: null })
      }),
    )
  }

  function renderForm() {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <ConfigForm
          projectId="own"
          projectPath="/work/own"
          script="train.py"
          place="local"
          text=""
          autoFillMonitor={false}
          onMonitorCleared={() => {}}
          onChange={() => {}}
        />
      </QueryClientProvider>,
    )
  }

  const base = {
    experiment: { name: 'demo', device: 'auto' },
    trainer: { epochs: 3, monitor: null, mode: 'min', resume_from: null },
    optimizer: { name: 'Adam', params: {} },
    scheduler: { name: null, params: {} },
  }

  it('data.batch_size が無ければバッチサイズの欄を出さず, あれば出す', async () => {
    stub(base, false)
    renderForm()
    expect(await screen.findByLabelText('デバイス')).toHaveValue('auto')
    expect(screen.queryByLabelText('バッチサイズ')).toBeNull()
    cleanup()
    vi.unstubAllGlobals()
    stub({ ...base, data: { batch_size: 32 } }, false)
    renderForm()
    expect(await screen.findByLabelText('バッチサイズ')).toHaveValue(32)
  })

  it('設定にエポック数の説明が書いてあれば, 欄の下に出す', async () => {
    stub({ ...base, hints: { trainer: { epochs: '初めの値は長めです。' } } }, false)
    renderForm()
    expect(await screen.findByLabelText('エポック数')).toHaveAccessibleDescription(
      '初めの値は長めです。',
    )
  })

  it.each([
    undefined,
    null,
    '長めです。',
    ['長めです。'],
    { trainer: '長めです。' },
    { trainer: { epochs: 910 } },
    { trainer: { epochs: { text: '長めです。' } } },
    { trainer: { epoch: '長めです。' }, data: { batch_size: '長めです。' } },
  ])('エポック数の説明が無いか文でない設定 (%j) では, 何も足さない', async (hints) => {
    stub({ ...base, data: { batch_size: 32 }, hints }, false)
    renderForm()
    const epochs = await screen.findByLabelText('エポック数')
    expect(epochs).toHaveValue(3)
    expect(epochs).not.toHaveAccessibleDescription()
    expect(screen.queryByText(/長めです/)).toBeNull()
  })

  it.each([
    [undefined, true],
    [true, true],
    [false, false],
  ])('ベストモデルを選ぶか (%j) に合わせて, 検証の間隔の説明を替える', async (selects, told) => {
    const trainer = { ...base.trainer, valid_every_n_epochs: 1, select_best: selects }
    stub({ ...base, trainer }, false)
    renderForm()
    const field = await screen.findByLabelText('検証の間隔')
    expect(field).toHaveAccessibleDescription(
      told
        ? /その中からベストモデルを選びます/
        : /ベストモデルを選ばず、最後のエポックの重みを残します/,
    )
    expect(screen.queryAllByText(/ベストモデルを選びます/)).toHaveLength(told ? 1 : 0)
  })

  it('実験の一覧を読めなければ, 再開の欄の下に理由を出す', async () => {
    stub(base, true)
    renderForm()
    const select = await screen.findByLabelText('再開')
    await vi.waitFor(() => expect(select).toHaveAccessibleDescription(/実験の一覧を読めないので/))
  })
})
