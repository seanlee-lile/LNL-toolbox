(function () {
  "use strict";

  window.parameterChoiceHelp = {
    options(choices, current) {
      return choices.map(function (option) {
        return '<option value="' + esc(option.value) + '" data-description="' + esc(option.description || '') + '"' + (option.value === String(current) ? ' selected' : '') + (option.unsupported ? ' disabled' : '') + '>' + esc(option.label) + '</option>';
      }).join('');
    },
    render(choices, current) {
      const description = choices?.find(function (option) { return option.value === String(current); })?.description || '';
      return '<small class="parameter-choice-note" data-parameter-choice-note' + (description ? '' : ' hidden') + '>' + esc(description) + '</small>';
    },
    update(input) {
      if (input.tagName !== 'SELECT') return;
      const note = input.parentElement.querySelector('[data-parameter-choice-note]');
      if (!note) return;
      note.textContent = input.selectedOptions[0]?.dataset.description || '';
      note.hidden = !note.textContent;
    }
  };

  // Both parameter editors use the same typed controls for lists containing
  // selectable strings. The hidden JSON value remains the API representation.
  window.parameterListEditor = {
    render(field, value, readonly) {
      if (typeof value === "string") { try { value = JSON.parse(value); } catch (_) { value = field.value; } }
      return field.rows.map(function (row, index) {
        return '<fieldset><legend>' + (index + 1) + '</legend>' + row.map(function (child) {
          const current = value?.[index]?.[child.key] ?? child.value;
          const attrs = ' data-parameter-list="' + esc(field.path) + '" data-list-index="' + index + '" data-list-key="' + esc(child.key) + '" data-list-kind="' + esc(child.kind) + '"' + (readonly ? ' disabled' : '');
          let control;
          if (child.choices) {
            const options = child.choices.some(function (option) { return option.value === String(current); }) ? child.choices : [{value:String(current), label:"当前配置含未支持选项", unsupported:true}, ...child.choices];
            control = '<select' + attrs + '>' + window.parameterChoiceHelp.options(options, current) + '</select>';
          } else {
            control = '<input type="' + (child.kind === 'boolean' ? 'checkbox' : 'number') + '" step="any"' + attrs + (child.kind === 'boolean' ? (current ? ' checked' : '') : ' value="' + esc(current) + '"') + '>';
          }
          return '<label><span>' + esc(child.label) + '</span>' + control + (child.choices ? window.parameterChoiceHelp.render(child.choices, current) : '') + '<small>' + esc(child.note) + '</small></label>';
        }).join('') + '</fieldset>';
      }).join('');
    },
    bind(root, findBacking) {
      root.querySelectorAll('[data-parameter-list]').forEach(function (input) {
        input.addEventListener(input.tagName === 'SELECT' ? 'change' : 'input', function () {
          window.parameterChoiceHelp.update(input);
          const backing = findBacking(input.dataset.parameterList);
          const value = JSON.parse(backing.value);
          value[Number(input.dataset.listIndex)][input.dataset.listKey] = input.dataset.listKind === 'boolean' ? input.checked : input.dataset.listKind === 'number' ? Number(input.value) : input.value;
          backing.value = JSON.stringify(value);
          backing.dispatchEvent(new Event('input', {bubbles:true}));
        });
      });
    }
  };

  const state = {
    path: "",
    probe: null,
    dataset: null,
    registered: [],
    noise: null,
    noiseSelection: { kind: "clean", key: "clean", rate: null, seed: 1 },
    nativeRateMode: "unknown",
    methods: [],
    methodCheckSignature: "",
    selectedPaperId: "",
    pendingPaper: null,
    methodInputs: {},
    labelsConfirmed: false,
    plan: null,
    planSchema: null,
    scheduleStash: {},
    expandedSchedules: {},
    parameterDraft: {},
    segmentedPaths: {},
    parameterError: "",
    review: null,
    methodListExpanded: false,
    currentStep: 0,
    loading: false,
    loadingMessage: "",
    loadingSlow: false,
    error: ""
  };
  let context = null;
  let panel = null;
  let loadingTimer = null;
  let activeRequests = 0;
  let renderedStep = null;
  let reviewToken = 0;
  let methodsToken = 0;
  let planToken = 0;
  let registeredLoaded = false;
  let noiseInitialized = false;
  const reads = new Map();
  const plans = new Map();
  const methods = new Map();
  const registeredDatasets = new Map();
  const datasetRevisions = new Map();

  function reuse(map, key, load) {
    if (map.has(key)) return map.get(key);
    const pending = Promise.resolve(load()).catch(function (error) {
      if (map.get(key) === pending) map.delete(key);
      throw error;
    });
    map.set(key, pending);
    return pending;
  }

  function readOnce(url, message) {
    return reuse(reads, url, function () { return request(url, undefined, message); });
  }

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (char) {
      return {"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[char];
    });
  }
  function statusLabel(status) {
    return ({ready:"基础条件满足", needs_input:"需要补充输入", unsupported:"当前实现不适用", metadata_error:"兼容性元数据不完整"})[status] || status;
  }
  function mountExternalResources(node, source, openPaper, onDownloaded, compact = false) {
    if (!node) return;
    const query = new URLSearchParams(source);
    let timer = null;
    let wasDownloading = false;
    async function refresh() {
      if (!node.isConnected) { if (timer) clearTimeout(timer); return; }
      try {
        const url = "/api/external-resources?" + query;
        const pending = reuse(reads, url, async function () {
          const response = await fetch(url);
          const data = await response.json();
          if (!response.ok) throw new Error(data.error || "无法检查外部数据");
          return data;
        });
        const payload = await pending.finally(function () {
          if (reads.get(url) === pending) reads.delete(url);
        });
        if (!node.isConnected) return;
        const items = payload.resources || [];
        const downloading = items.some(function (item) { return item.status === "downloading"; });
        const completed = wasDownloading && !downloading && items.every(function (item) { return item.ready; });
        wasDownloading = downloading;
        node.innerHTML = items.length ? '<div class="' + (compact ? 'qs-feedback' : 'guide-card') + '">' + (compact ? '' : '<h3>外部数据</h3>') + items.map(function (item) {
          const label = item.ready ? "已就绪" : item.status === "downloading" ? "正在下载…" : item.status === "failed" ? "下载失败" : "尚未准备";
          return '<div><strong>' + (compact ? '外部数据 ' : '') + esc(item.title) + '：' + label + '</strong>' + (compact ? '' : '<p class="helper">' + esc(item.note) + '</p><p>文件放置路径：<code style="overflow-wrap:anywhere">' + esc(item.path) + '</code></p>') +
            (item.error ? '<p class="status failed">' + esc(item.error) + '</p>' : '') +
            '<div class="actions">' + (!item.ready && item.downloadable ? '<button type="button" data-external-download="' + esc(item.id) + '"' + (item.status === "downloading" ? ' disabled' : '') + '>一键下载</button>' : '') +
            (item.url && !compact ? '<a href="' + esc(item.url) + '" target="_blank" rel="noreferrer">自行下载</a>' : '') +
            (openPaper && !item.ready ? '<button type="button" class="secondary" data-external-paper>前往论文栏查看准备说明</button>' : '') + '</div></div>';
        }).join('') + '<button type="button" class="secondary" data-external-refresh>刷新状态</button></div>' : '';
        const refreshStatus = function () {
          if (!node.isConnected) return;
          reads.delete(url);
          return refresh();
        };
        node.querySelector("[data-external-refresh]")?.addEventListener("click", refreshStatus);
        node.querySelectorAll("[data-external-paper]").forEach(function (button) { button.onclick = openPaper; });
        node.querySelectorAll("[data-external-download]").forEach(function (button) {
          button.onclick = async function () {
            button.disabled = true;
            button.textContent = "正在开始下载…";
            try {
              const result = await fetch("/api/external-resources/download", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(Object.assign({}, source, {resource:button.dataset.externalDownload}))});
              const body = await result.json();
              if (!result.ok) throw new Error(body.error || "下载失败");
              wasDownloading = true;
              await refreshStatus();
            } catch (error) {
              if (!node.isConnected) return;
              button.disabled = false;
              button.textContent = "重试下载";
              const message = document.createElement("p");
              message.className = "status failed";
              message.textContent = "下载失败：" + error.message + "。请前往论文栏查看下载链接和放置路径。";
              node.appendChild(message);
            }
          };
        });
        if (timer) clearTimeout(timer);
        if (downloading) timer = setTimeout(refreshStatus, 1000);
        if (completed && onDownloaded) onDownloaded();
      } catch (error) {
        if (!node.isConnected) return;
        node.replaceChildren();
        const message = document.createElement("p");
        message.textContent = "外部数据检查失败：" + error.message;
        node.appendChild(message);
        if (openPaper) {
          const button = document.createElement("button");
          button.textContent = "前往论文栏";
          button.onclick = openPaper;
          node.appendChild(button);
        }
      }
    }
    node.textContent = "正在检查外部数据…";
    refresh();
  }
  window.paperExternalResources = {mount:mountExternalResources};
  function beginLoading(message) {
    state.loading = true;
    state.loadingMessage = message || "正在处理…";
    state.loadingSlow = false;
    if (loadingTimer) window.clearTimeout(loadingTimer);
    loadingTimer = window.setTimeout(function () {
      if (state.loading) {
        state.loadingSlow = true;
        render();
      }
    }, 2200);
    render();
  }
  function endLoading() {
    state.loading = false;
    state.loadingMessage = "";
    state.loadingSlow = false;
    if (loadingTimer) window.clearTimeout(loadingTimer);
    loadingTimer = null;
    render();
  }
  function request(url, options, message) {
    activeRequests++;
    beginLoading(message);
    return fetch(url, options).then(function (response) {
      return response.json().then(function (payload) {
        if (!response.ok) throw new Error(payload.error || "Quick Start 请求失败");
        return payload;
      });
    }).finally(function () {
      if (--activeRequests === 0) endLoading();
    });
  }
  function post(url, body, message) {
    return request(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)}, message);
  }
  function loadingMarkup() {
    if (!state.loading) return "";
    const slowHint = state.loadingMessage.startsWith("正在登记数据集")
      ? "首次验收需要读取训练和测试样本，请勿重复点击。"
      : "正在处理当前步骤；已验收数据集不会重新读取图像，请勿重复点击。";
    return '<div class="qs-loading" role="status" aria-live="polite"><span class="qs-spinner" aria-hidden="true"></span><div><strong>' + esc(state.loadingMessage) + '</strong>' + (state.loadingSlow ? '<p>' + slowHint + '</p>' : '<p>请稍候，界面会在完成后自动更新。</p>') + '</div></div>';
  }
  function setStatus(message, kind) {
    if (context && context.status) context.status(message, kind || "");
  }
  function loadRegistered() {
    return readOnce("/api/datasets", "正在读取数据集…").then(function (payload) {
      state.registered = (payload.datasets || []).filter(function (item) { return item.location; });
      registeredLoaded = true;
    }).catch(function (error) { state.error = String(error.message || error); });
  }
  function pickPath() {
    return post("/api/picker", {mode:"folder", kind:"all", initial:state.path}, "正在打开路径选择器…").then(function (payload) {
      if (!payload.cancelled) changeDatasetPath(payload.path || state.path);
    }).catch(function (error) { state.error = String(error.message || error); render(); });
  }
  function changeDatasetPath(path, redraw = true) {
    path = String(path || "").trim();
    if (path === state.path) return true;
    if (!confirmConfigurationChange()) return false;
    state.path = path;
    state.probe = null;
    state.dataset = null;
    state.noise = null;
    state.methods = [];
    state.plan = null;
    state.planSchema = null;
    state.parameterDraft = {};
    state.segmentedPaths = {};
    state.scheduleStash = {};
    state.expandedSchedules = {};
    state.methodInputs = {};
    state.selectedPaperId = "";
    state.pendingPaper = null;
    state.labelsConfirmed = false;
    state.methodListExpanded = false;
    state.parameterError = "";
    state.review = null;
    reviewToken++;
    methodsToken++;
    planToken++;
    state.error = "";
    state.currentStep = 0;
    if (redraw) render();
    return true;
  }
  function confirmConfigurationChange() {
    const changed = Object.keys(state.methodInputs || {}).length > 0
      || state.parameterDraft._repartitionValidation === true
      || (!state.planSchema?.fields?.length && Object.keys(state.parameterDraft).length > 0)
      || parameterPatches(true).some(function (patch) {
      const field = state.planSchema?.fields?.find(function (item) { return item.path === patch.path; });
      return Object.prototype.hasOwnProperty.call(state.parameterDraft, patch.path) && JSON.stringify(patch.value) !== JSON.stringify(field?.value);
    });
    return !changed || window.confirm("切换数据集或论文会重新加载对应 YAML，并丢弃当前未保存的参数修改。是否继续？");
  }
  function renderProbe() {
    if (!state.probe) return "";
    if (state.probe.status === "detected") return '<div class="qs-feedback qs-success">✓ 检测到 ' + esc(state.probe.candidates[0].adapter) + '，可以继续登记并 inspect。</div>';
    if (state.probe.status === "already_registered") return '<div class="qs-feedback qs-success">✓ 已登记：' + esc(state.probe.existing_alias) + '</div>';
    if (state.probe.status === "ambiguous") return '<div class="qs-feedback qs-warning"><strong>检测到多个可能格式</strong>' + state.probe.candidates.map(function (item) { return '<button type="button" class="secondary qs-candidate" data-adapter="' + esc(item.adapter) + '">' + esc(item.adapter) + ' · ' + esc(item.reason) + '</button>'; }).join("") + '</div>';
    return '<div class="qs-feedback qs-error">暂时无法自动识别此路径。可以转到“数据集”工作区手动登记。</div>';
  }
  function renderDataset() {
    const registered = state.registered.length ? '<label>使用过的数据集<select id="qs-registered"><option value="">选择一个</option>' + state.registered.map(function (item) { return '<option value="' + esc(item.location) + '"' + (item.name === state.dataset?.alias ? ' selected' : '') + '>' + esc(item.name + " · " + item.adapter) + '</option>'; }).join("") + '</select></label>' : "";
    const noise = state.noise || state.dataset;
    const status = noise?.noise_status || "unknown";
    const statusLabel = status === "clean" ? "已确认干净" : status === "noisy" ? "已确认含噪" : "标签干净性未确认";
    const evidence = noise?.status_source === "inspected" ? "验收时对照观测标签与干净标签" : noise?.status_source === "declared" ? "依据已登记的数据集声明" : "尚无足够证据";
    const rate = noise?.noise_rate;
    const rateText = status === "noisy" ? (rate?.value == null ? "原始噪声率尚未知晓" : "原始噪声率 " + Number(rate.value).toLocaleString() + (rate.status === "estimated" ? "（估计值）" : "（已知值）")) : "";
    const summary = state.dataset ? '<div class="qs-dataset-card"><strong>✓ ' + esc(state.dataset.display_name) + '</strong><p>' + esc(state.dataset.train_size) + ' train / ' + esc(state.dataset.test_size) + ' test · ' + esc(state.dataset.num_classes) + ' 类</p><p><b>带噪情况：</b>' + esc(statusLabel) + '；' + esc(evidence) + '</p>' + (rateText ? '<p>' + esc(rateText) + '</p>' : '') + '</div>' : "";
    return '<section class="qs-step"><h3>1. 数据集</h3><p>选择数据目录或压缩包，点击“下一步”后识别并登记。支持官方 CIFAR 文件和通用 dataset.yaml＋samples.csv；ZIP、tar.gz 会安全解压后使用同一识别流程。若格式不明确，会先让你选择。</p><div class="qs-path-row"><input id="qs-path" value="' + esc(state.path) + '" placeholder="数据目录或 .zip / .tar.gz 路径"><button type="button" id="qs-pick" class="secondary">选择目录</button></div>' + registered + renderProbe() + summary + '</section>';
  }
  function renderNoise() {
    if (!state.dataset || !state.noise) return "";
    const native = ["native", "noisy"].includes(state.noise.dataset_state);
    const unknown = state.noise.requires_confirmation && !state.labelsConfirmed;
    const rate = state.noise.noise_rate || {};
    const noisy = native ? '<div class="qs-feedback qs-warning"><strong>训练标签已含噪声</strong><p>直接使用数据集原始观测标签，不再次叠加人工噪声。</p>' +
      (rate.value == null ? '<label>能否提供原始标签的噪声率？<select id="qs-native-rate-status"><option value="unknown"' + (state.nativeRateMode === "unknown" ? ' selected' : '') + '>目前不知道，继续使用原始标签</option><option value="known"' + (state.nativeRateMode === "known" ? ' selected' : '') + '>知道准确值</option><option value="estimated"' + (state.nativeRateMode === "estimated" ? ' selected' : '') + '>只有估计值</option></select></label>' +
        (state.nativeRateMode === "unknown" ? '<p class="helper">不知道时不填写推测数字；需要噪声率的方法会继续提示补充输入。</p>' : '<div class="qs-noise-inputs"><label>原始噪声率（0 到 1）<input id="qs-native-rate-value" type="number" min="0" max="1" step="0.001" placeholder="例如 0.2"></label><label>数值依据<input id="qs-native-rate-source" placeholder="例如官方标注说明或本地测量"></label></div><button type="button" id="qs-save-native-rate" class="secondary">保存为数据集事实</button><p class="helper">这里填写的是已有标签的实际或估计错误比例，不会重新生成标签，也不是论文方法的噪声率先验。</p>') : '<p>原始噪声率：' + esc(rate.value) + (rate.status === "estimated" ? '（估计值）' : '（已知值）') + (rate.provenance ? '；依据：' + esc(rate.provenance) : '') + '</p>') + '</div>' : "";
    const addNoise = state.noiseSelection.kind === "synthetic";
    const syntheticOptions = (state.noise.options || []).filter(function (item) { return item.key !== "clean"; });
    const selected = syntheticOptions.find(function (item) { return item.key === state.noiseSelection.key; });
    const clean = '<div class="qs-feedback qs-success"><strong>训练标签已确认干净</strong><p>可直接使用原始标签，也可以为噪声学习实验主动生成标签噪声；这不会修改磁盘上的原始数据集。</p></div>' +
      '<label class="qs-noise-choice"><input id="qs-add-noise" type="checkbox"' + (addNoise ? ' checked' : '') + '>是否添加人工标签噪声？</label>' +
      (addNoise ? '<label>加噪类型<select id="qs-noise"><option value=""' + (!selected ? ' selected' : '') + '>请选择噪声类型</option>' + syntheticOptions.map(function (item) { return '<option value="' + esc(item.key) + '"' + (item.key === selected?.key ? ' selected' : '') + '>' + esc(item.label) + '</option>'; }).join("") + '</select></label>' +
        (selected?.description ? '<p class="helper">' + esc(selected.description) + '</p>' : '') +
        (selected?.key === "binary_asymmetric_rcn" ? '<div class="qs-noise-inputs"><label>正类翻转率<input id="qs-rho-positive" type="number" min="0" max="1" step="0.01" value="' + esc(state.noiseSelection.rho_positive ?? 0.2) + '"></label><label>负类翻转率<input id="qs-rho-negative" type="number" min="0" max="1" step="0.01" value="' + esc(state.noiseSelection.rho_negative ?? 0.1) + '"></label></div><p class="helper">分别表示真实正类被标成负类、真实负类被标成正类的概率；两者之和必须小于 1。</p>' :
        selected?.requires_rate ? '<label>' + (selected.key === "official_uniform_flip" ? '标签替换比例' : '人工噪声率') + '<input id="qs-rate" type="number" min="0" max="1" step="0.01" value="' + esc(state.noiseSelection.rate == null ? "0.2" : state.noiseSelection.rate) + '"></label><p class="helper">' + (selected.key === "official_uniform_flip" ? '替换后可能与原标签相同，因此实际错误比例可能更低。' : selected.key === "pdl" ? '控制生成实例依赖噪声的目标比例。' : '控制标签翻转比例。') + '</p>' : '') +
        (selected?.key === "pairflip" ? '<p class="helper">当前翻转方向固定为：' + Array.from({length:state.dataset.num_classes}, function (_, i) { return i + ' → ' + ((i + 1) % state.dataset.num_classes); }).join('，') + '。当前不能在这里修改方向。</p>' : '') +
        (selected?.key === "symmetric" ? '<p class="helper">翻转后，在其余类别中均匀选择目标。</p>' : '') +
        (selected?.key === "pdl" ? '<p class="helper">以输入的噪声率为截断正态分布的位置参数，标准差固定为 0.1；结合样本输入和随机权重生成翻转概率。</p>' : '') +
        (selected?.key === "class_conditional" ? '<label>类别转移矩阵<textarea id="qs-transition-matrix" rows="8" style="width:100%">' + esc(JSON.stringify(state.noiseSelection.transition_matrix || Array.from({length:state.dataset.num_classes}, function (_, row) { return Array.from({length:state.dataset.num_classes}, function (_, col) { return Number(row === col); }); }))) + '</textarea></label><p class="helper">填写 JSON 二维数组。第 i 行第 j 列是原类别 i 被标为类别 j 的概率；每行之和必须为 1。默认单位矩阵不会翻转任何标签。</p>' : '') +
        (selected?.key === "external_torch" ? '<label>外部标签文件路径<span class="path-control"><input id="qs-noise-path" value="' + esc(state.noiseSelection.path || "") + '" placeholder="例如 data/cal/IDN_0.2_C10.pt"><button type="button" id="qs-noise-pick" aria-label="浏览外部标签文件">浏览</button></span></label>' + (!state.noiseSelection.path ? '<p class="qs-feedback qs-warning">请选择外部标签文件后继续。</p>' : '') + '<p class="helper">文件包含 clean_label_train 和 noise_label_train，顺序须与当前训练池一致；子集需要使用对齐后的标签文件。</p>' : '') : '<p class="helper">不加噪：按登记的干净标签直接训练；不需要噪声率。</p>');
    const unknownMessage = '<div class="qs-feedback qs-warning"><strong>训练标签的干净性尚不能确认</strong><p>现有数据资料不足以判断其是否含噪，不能默认它是干净数据并提供人工加噪。可先在“数据集”中补充有依据的标签事实；也可以只按当前观测标签继续检查方法。</p><button type="button" id="qs-open-dataset-facts" class="secondary">查看数据集事实</button> <button type="button" id="qs-confirm-labels" class="secondary">按当前标签继续</button></div>';
    const mismatch = noiseDatasetMismatch();
    const warning = mismatch ? '<div class="qs-feedback qs-warning">' + esc(mismatch) +
      ' <button type="button" id="qs-use-dataset-noise" class="secondary">使用当前数据集的标签设置</button></div>' : "";
    return '<section id="qs-noise-step" class="qs-step"><h3>2. 标签噪声</h3>' + warning + (native ? noisy : unknown || state.noise.dataset_state === "unknown" ? unknownMessage : clean) +
      '<label>实验随机种子<input id="qs-seed" type="number" min="0" step="1" value="' + esc(state.noiseSelection.seed == null ? "1" : state.noiseSelection.seed) + '"></label><p class="helper">同一个种子用于本次实验的数据划分、人工加噪（若启用）和其他随机步骤。</p></section>';
  }
  function methodCard(item) {
    const selected = item.paper_id === state.selectedPaperId ? " selected" : "";
    const selectable = item.status === "ready" || item.status === "needs_input";
    const reasons = item.status === "needs_input" ? "选择后查看需要补充的条件" : (item.reasons || []).join("；");
    return '<button type="button" class="qs-method-card qs-status-' + esc(item.status) + selected + '" data-paper="' + esc(item.paper_id) + '"' + (selectable ? "" : ' disabled aria-disabled="true"') + '><strong>' + esc(item.acronym) + '</strong><span>' + esc(item.title) + '</span><small>' + esc(item.venue) + ' ' + esc(item.year) + ' · ' + esc(statusLabel(item.status)) + '</small><p>' + esc(item.summary) + '</p>' + (reasons ? '<small>' + esc(reasons) + '</small>' : "") + '</button>';
  }
  function renderMethods() {
    if (!state.dataset || !state.methods.length) return "";
    const groups = ["ready", "needs_input", "unsupported", "metadata_error"];
    const selected = state.methods.find(function (item) { return item.paper_id === state.selectedPaperId; });
    const expanded = !state.selectedPaperId || state.methodListExpanded;
    const selectedSummary = selected
      ? '<span class="qs-method-selection">已选择：' + esc(selected.acronym || selected.paper_id) + ' · ' + esc(selected.title || '') + '；点击标题可更换论文</span>'
      : '<span class="qs-method-selection">请选择一篇论文方法；兼容性状态会按数据集和噪声显示</span>';
    const cards = groups.map(function (status) { const items = state.methods.filter(function (item) { return item.status === status; }); return items.length ? '<div class="qs-method-group"><h4>' + statusLabel(status) + '</h4>' + items.map(methodCard).join("") + '</div>' : ""; }).join("");
    return '<details id="qs-methods-panel" class="qs-step qs-methods-panel"' + (expanded ? ' open' : '') + '><summary><strong>3. 方法（' + state.methods.length + '）</strong>' + selectedSummary + '</summary><div class="qs-methods-body">' + cards + '</div></details>';
  }
  function renderPlan() {
    if (!state.plan) return "";
    const plan = state.plan;
    const method = state.methods.find(function (item) { return item.paper_id === state.selectedPaperId; }) || {};
    const pathMap = {};
    (method.required_input_paths || []).forEach(function (item) { pathMap[item[0]] = item[1] || []; });
    const unresolved = plan.required_user_inputs || [];
    const fields = [];
    const manual = [];
    let needsNoiseSelection = false;
    let needsExternalLabels = false;
    let needsPrior = false;
    const needsClassDependentNoise = unresolved.includes("config:requires_class_dependent_noise");
    unresolved.forEach(function (name) {
      if (name === "noise_rate_prior") {
        needsPrior = true;
        return;
      }
      if (name === "config:requires_external_noise_labels") {
        needsExternalLabels = true;
        return;
      }
      const paths = pathMap[name] || [];
      if (!paths.length) { manual.push(name); return; }
      paths.forEach(function (path) {
        const key = path.join(".");
        if (["noise.name", "noise.rho_positive", "noise.rho_negative"].includes(key)) {
          needsNoiseSelection = true;
          return;
        }
        const labels = {
          "risk.rho_positive":"正类标签翻转率", "risk.rho_negative":"负类标签翻转率",
          "pipeline.transition_estimator.matrix":"当前噪声的类别转移矩阵（K×K）",
          "transition.matrix":"当前噪声的类别转移矩阵（K×K）",
          "transition.artifact":"转移矩阵文件路径",
          "trusted_validation.source":"可信验证样本来源",
          "trusted_validation.manifest":"可信验证样本清单路径",
          "pipeline.weight_provider.artifact_path":"Mentor 网络权重文件路径"
        };
        const label = labels[key];
        if (!label) { manual.push("请在论文配置中补充该方法的专用输入"); return; }
        const value = state.methodInputs[key] == null ? "" : state.methodInputs[key];
        if (key.endsWith(".matrix")) {
          fields.push('<label>' + label + '<textarea class="qs-required-input" data-input-key="' + esc(key) + '" placeholder="按类别顺序填写矩阵，例如 [[0.8,0.2],[0.2,0.8]]">' + esc(value) + '</textarea><small>只能填写与当前噪声类型、比例和类别顺序相符的矩阵；不能沿用另一种噪声的论文矩阵。</small></label>');
        } else {
          fields.push('<label>' + label + '<input class="qs-required-input" data-input-key="' + esc(key) + '" value="' + esc(value) + '" placeholder="请填写有依据的值"></label>');
        }
      });
    });
    if (needsPrior && !needsNoiseSelection) {
      const priorLabel = state.selectedPaperId === "jocor" ? "estimated_noise_rate" : "方法噪声率";
      const priorNote = state.selectedPaperId === "jocor" ? '<small>原生带噪数据的噪声率未知，请填写估计值。此值只用于样本筛选，不会给数据加噪。</small>' : '';
      fields.unshift('<label>' + priorLabel + '<input class="qs-required-input" data-input-key="noise_rate_prior" type="number" min="0" max="1" step="0.01" value="' + esc(state.methodInputs.noise_rate_prior ?? "") + '">' + priorNote + '</label>');
    }
    const inputs = fields.length ? '<div class="qs-feedback qs-warning"><strong>补充方法输入</strong><div class="qs-required-inputs">' + fields.join("") + '</div><button type="button" id="qs-apply-inputs" class="secondary">应用并重新检查</button></div>' : "";
    const noisePrompt = needsNoiseSelection ? '<div class="qs-feedback qs-warning">' + (needsClassDependentNoise ? '当前实现需要类别相关噪声。' : '当前配置需要带噪训练标签。') + '<button type="button" id="qs-back-to-noise" class="secondary">返回第 2 步设置标签噪声</button></div>' : "";
    const externalPrompt = needsExternalLabels ? '<div class="qs-feedback qs-warning">当前 CAL 配置使用外部标签文件。<button type="button" id="qs-open-paper-resources" class="secondary">查看论文外部数据</button></div>' : "";
    const manualLabels = {clean_train_labels:"可核实的干净训练标签", dataset_noise_rate:"数据集原始噪声率", noise_manifest:"与当前样本对应的噪声记录", method_requirements:"方法兼容性资料"};
    const manualNote = manual.length ? '<div class="qs-feedback qs-warning">还缺少不能凭空生成的资料：' + esc(Array.from(new Set(manual.map(function (name) { return manualLabels[name] || (name.startsWith("pretrained:") ? "预训练模型文件" : name.startsWith("请在") ? name : "方法专用输入"); }))).join("、")) + '。请在数据集或论文配置中核对。</div>' : "";
    const details = unresolved.length ? [] : (plan.details || []);
    const problem = plan.status === "ready" || unresolved.length ? "" : '<div class="qs-feedback qs-warning"><strong>运行前还需处理</strong><p>' + esc(plan.summary) + '</p>' + details.map(function (detail) { return '<p>' + esc(detail) + '</p>'; }).join("") + '</div>';
    const transitionNote = plan.status === "ready" && state.selectedPaperId === "loss-correction" && ["symmetric", "pairflip", "binary_asymmetric_rcn"].includes(state.noiseSelection.key) ? '<p class="qs-feedback">原论文配置的转移矩阵不适用于当前噪声；已按第 2 步的类型、比例和当前类别数生成对应矩阵，原 Recipe 未改动。</p>' : "";
    const labelSummary = plan.status === "ready" ? details.filter(detail => detail.startsWith("外部标签："))
      .map(detail => '<p class="qs-feedback">' + esc(detail) + '</p>').join("") : "";
    return '<section class="qs-step"><h3>4. 运行计划</h3>' + problem + noisePrompt + externalPrompt + inputs + manualNote + transitionNote + labelSummary + renderPlanParameters() + '</section>';
  }

  function reviewSignature() {
    return JSON.stringify([state.plan?.plan_id, state.plan?.status, state.plan?.command, state.plan?.dry_run_command,
      state.planSchema?.fields.map(function (field) { return [field.path, field.value]; }),
      state.parameterDraft, state.methodInputs, state.dataset?.alias]);
  }
  function reviewTitle(review) {
    return ({saving:"正在准备参数审查…", validating:"正在启动检查环境并审查参数…", rehearsing:"参数检查通过，正在预演…", ready:"参数检查和预演均已通过", started:"训练已启动", error:"检查未通过"})[review?.phase] || "请返回运行计划，点击下一步进行检查";
  }
  function reviewLines(review) {
    return review?.lines || [];
  }
  function reviewInformation(review, ready) {
    return [(ready || review?.phase === "started") ? review?.summary : "", review?.locations].filter(Boolean).join("\n\n");
  }
  function draftReviewSummary(details) {
    if (!details) return "";
    const before = JSON.stringify(details.validation_before);
    const after = JSON.stringify(details.validation_after);
    const split = before === after ? "验证划分：" + after : "验证划分：" + before + " → " + after;
    const paper = (details.paper_changes || []).map(function (change) {
      return change.path + ": " + JSON.stringify(change.changed_from) + " → " + JSON.stringify(change.value);
    });
    return [split, paper.length ? "偏离论文参考参数：\n" + paper.join("\n") : ""].filter(Boolean).join("\n");
  }
  function updateReview() {
    const center = panel?.querySelector(".qs-review-center");
    if (!center) return;
    const review = state.review;
    const ready = review?.phase === "ready" && review.signature === reviewSignature();
    const text = function (selector, value) {
      const node = center.querySelector(selector);
      if (node.textContent !== value) node.textContent = value;
      return node;
    };
    center.querySelector(".qs-spinner").hidden = !["saving", "validating", "rehearsing"].includes(review?.phase);
    text("[data-review-title]", reviewTitle(review));
    const information = reviewInformation(review, ready);
    text("[data-review-locations]", information).hidden = !information;
    text("[data-review-error]", review?.error || "").hidden = review?.phase !== "error";
    const lines = reviewLines(review);
    center.querySelector("[data-review-output]").hidden = !lines.length;
    text("[data-review-output] pre", lines.join("\n"));
    center.querySelector("#qs-run").disabled = !ready;
  }
  function renderReview() {
    const review = state.review;
    const ready = review?.phase === "ready" && review.signature === reviewSignature();
    const busy = ["saving", "validating", "rehearsing"].includes(review?.phase);
    const lines = reviewLines(review);
    const information = reviewInformation(review, ready);
    const training = review?.phase === "started" ? '<section id="qs-training-output" hidden aria-live="polite"><h4>训练进度</h4><div id="qs-training-summary" class="helper"></div><progress id="qs-training-progress" max="100" aria-label="训练进度"></progress><div id="qs-training-progress-label" class="helper"></div></section>' : '';
    return '<section class="qs-step"><h3>5. 检查与确认</h3>' + training + '<div class="qs-review-center" aria-live="polite"><span class="qs-spinner" aria-hidden="true"' + (busy ? '' : ' hidden') + '></span><h4 data-review-title>' + esc(reviewTitle(review)) + '</h4><pre data-review-locations' + (information ? '' : ' hidden') + '>' + esc(information) + '</pre><pre data-review-error class="qs-review-errors" role="alert"' + (review?.phase === "error" ? '' : ' hidden') + '>' + esc(review?.error) + '</pre><details data-review-output' + (lines.length ? '' : ' hidden') + '><summary>完整 CLI 输出</summary><pre>' + esc(lines.join("\n")) + '</pre></details><button type="button" id="qs-run" class="primary"' + (ready ? '' : ' disabled') + '>确认并开始训练</button></div></section>';
  }

  function parameterValue(field) {
    return Object.prototype.hasOwnProperty.call(state.parameterDraft, field.path)
      ? state.parameterDraft[field.path] : field.value;
  }
  function trainingStageName(path) {
    return ({
      "t_revision.stage1.epochs":"初始分类器",
      "t_revision.classifier_initialization.epochs":"校正分类器",
      "t_revision.revision.epochs":"联合修正",
      "posterior_stage.epochs":"初始模型",
      "final_stage.epochs":"最终模型",
      "pretraining_stage.epochs":"特征预训练",
      "transition_stage.epochs":"噪声矩阵估计",
      "ensemble_stage.epochs":"集成训练",
      "dividemix.warmup.epochs":"双模型预热",
      "dividemix.training.epochs":"协同训练",
      "upm.stage1.epochs":"初始分类器",
      "upm.main.epochs":"软标签分类器",
      "dld.diffusion.epochs":"扩散训练",
      "warmup.epochs":"预热",
      "transition.epochs":"噪声矩阵估计",
      "lend.training.epochs":"主模型",
      "trainer.epochs":"主模型"
    })[path] || "";
  }
  function trainingBudgetLabel(field) {
    const stage = trainingStageName(field?.path);
    return field?.label || (stage ? field.path + "（" + stage + "训练轮数）" : field?.path || "");
  }
  function preprocessingExplanation(value) {
    return ({
      standard: "先将像素缩放到 0–1，再按颜色通道减去均值并除以标准差。",
      tensor_only: "将像素缩放到 0–1；不减均值、不除以标准差，此模式不支持随机数据增强。",
      gce2018: "从每张图片的各像素位置减去训练集在对应位置的平均值；不除以标准差。"
    })[value] || "使用当前配置指定的输入预处理方案。";
  }
  function modelChoices(field) {
    if (!/(?:^|\.)(?:model|models\.\d+)\.(variant|weights)$/.test(field.path)) return field.choices;
    const prefix = field.path.replace(/\.(variant|weights)$/, "");
    const fields = state.planSchema?.fields || [];
    const current = function (path, fallback) {
      const item = fields.find(function (candidate) { return candidate.path === path; });
      return item ? String(parameterValue(item)).toLowerCase() : String(fallback).toLowerCase();
    };
    const name = current(prefix + ".name", field.model_name);
    if (!name || name === "undefined" || name === "null") return field.choices;
    const variant = current(prefix + ".variant", field.model_variant || "standard");
    const cwd = state.selectedPaperId === "cwd" && prefix === "model";
    let values = ["standard"];
    if (field.path.endsWith(".variant")) {
      if (name === "preact_resnet18") values.push("dss_author", "dss_specific");
      else if (["resnet32", "resnet44"].includes(name)) values.push("loss_correction", "loss_correction_specific");
      else if (["resnet18", "resnet34", "resnet50", "resnet101"].includes(name) && !cwd) values.push("imagenet_standard");
      else if (name === "torchvision_resnet34") values = ["imagenet_standard"];
    } else {
      values = ["none"];
      if (name === "torchvision_resnet34") values = ["IMAGENET1K_V1"];
      else if (variant === "imagenet_standard" && ["resnet18", "resnet34", "resnet50", "resnet101"].includes(name) && !cwd) {
        values.push("imagenet1k_v1");
        if (["resnet50", "resnet101"].includes(name)) values.push("imagenet1k_v2");
      }
    }
    return values.map(function (value) { return (field.choices || []).find(function (item) { return item.value === value; }) || {value:value, label:value}; });
  }
  function parameterOptions(choices, value) {
    const current = String(value ?? "");
    const options = choices.some(option => option.value === current)
      ? choices : [{value:current, label:"当前配置含未支持选项", unsupported:true}, ...choices];
    return window.parameterChoiceHelp.options(options, current);
  }
  function singleModelChoice(choices, value) {
    return choices?.length === 1 && choices[0].value === String(value ?? "") ? choices[0] : null;
  }
  function updateModelOptions(editor, path) {
    if (!/(?:^|\.)(?:model|models\.\d+)\.(name|variant)$/.test(path)) return;
    const prefix = path.slice(0, path.lastIndexOf("."));
    for (const input of editor.querySelectorAll("select[data-qs-param]")) {
      const dependent = input.dataset.qsParam;
      if (dependent !== prefix + ".weights" && !(path.endsWith(".name") && dependent === prefix + ".variant")) continue;
      const field = state.planSchema.fields.find(item => item.path === dependent);
      const choices = field && modelChoices(field);
      if (!choices) continue;
      let value = parameterValue(field);
      if (field.editable && choices.length && !choices.some(choice => choice.value === String(value ?? ""))) {
        value = choices[0].value;
        state.parameterDraft[dependent] = value;
      }
      input.innerHTML = parameterOptions(choices, value);
      const fixed = input.parentElement.querySelector("[data-qs-model-fixed]");
      if (fixed) {
        const onlyChoice = singleModelChoice(choices, value);
        input.hidden = Boolean(onlyChoice);
        fixed.hidden = !onlyChoice;
        fixed.textContent = onlyChoice?.label || "";
      }
      window.parameterChoiceHelp.update(input);
    }
  }
  function renderParameterField(field, segmentable, modelLabel = "") {
    segmentable = Boolean(segmentable && field.editable && field.display_group !== "restricted");
    const value = parameterValue(field);
    const currentTrainCount = Number(state.dataset?.training_pool_size ?? state.dataset?.train_size);
    const split = field.split_reference && Number.isInteger(currentTrainCount) && currentTrainCount > 0;
    const selectedDataset = field.path === "data.name";
    const readonly = !field.editable || selectedDataset;
    const label = modelLabel || (selectedDataset ? "当前数据集" : trainingStageName(field.path) ? trainingBudgetLabel(field) : field.label || field.presentation_label || field.path);
    const choices = selectedDataset ? null : modelChoices(field);
    let control;
    if (field.kind === "boolean") {
      control = '<input type="checkbox" data-qs-param="' + esc(field.path) + '"' + (value ? ' checked' : '') + (readonly ? ' disabled' : '') + '>';
    } else if (field.rows) {
      control = '<textarea hidden data-qs-param="' + esc(field.path) + '">' + esc(typeof value === 'string' ? value : JSON.stringify(value)) + '</textarea>' + window.parameterListEditor.render(field, value, readonly);
    } else if (field.kind === "list" || field.kind === "object") {
      control = '<textarea data-qs-param="' + esc(field.path) + '"' + (readonly ? ' disabled' : '') + '>' + esc(JSON.stringify(value)) + '</textarea>';
    } else if (choices) {
      const current = String(value ?? "");
      const options = choices.some(function (option) { return option.value === current; })
        ? choices : [{value:current, label:"当前配置含未支持选项", unsupported:true}, ...choices];
      const onlyChoice = modelLabel && singleModelChoice(choices, current);
      control = '<select data-qs-param="' + esc(field.path) + '"' + (readonly ? ' disabled' : '') + (onlyChoice ? ' hidden' : '') + '>' + window.parameterChoiceHelp.options(options, current) + '</select>'
        + (modelLabel ? '<span data-qs-model-fixed' + (onlyChoice ? '' : ' hidden') + '>' + esc(onlyChoice?.label || '') + '</span>' : '');
    } else {
      const shown = selectedDataset ? state.dataset.alias : value == null ? "" : value;
      control = '<input type="' + (field.kind === "number" ? "number" : "text") + '" value="' + esc(shown) + '" data-qs-param="' + esc(field.path) + '"' + (split ? ' min="0" max="' + esc(currentTrainCount - 1) + '" step="1"' : '') + (readonly ? ' disabled' : '') + '>';
    }
    const noteText = (field.note || '') + (segmentable ? '勾选后在上方分段表中编辑。' : readonly && !selectedDataset ? '此项由训练流程固定，不能在网页修改。' : '');
    if (split) control = '<div class="qs-split-value">' + control + '<span>/ ' + esc(currentTrainCount) + '</span></div>';
    const paperSplit = field.split_reference ? '<small>原论文配置：' + esc(field.split_reference.count) + ' / ' + esc(field.split_reference.total) + (split && currentTrainCount !== field.split_reference.total ? '；初始值按此比例换算，可自行修改。' : '') + '</small>' : '';
    const preprocessingNote = choices && field.path === "data.preprocessing"
      ? '<small data-qs-preprocessing-note>' + esc(preprocessingExplanation(value)) + '</small>' : '';
    const note = (choices ? window.parameterChoiceHelp.render(choices, value) : '') + paperSplit + (preprocessingNote || (noteText ? '<small>' + esc(noteText) + '</small>' : '')) +
      (preprocessingNote && readonly ? '<small>此项由训练流程固定。</small>' : '');
    if (segmentable) {
      return '<div class="qs-parameter-field"><div class="qs-parameter-title"><strong>' + esc(label) + '</strong><label class="qs-segment-choice"><input type="checkbox" data-qs-segment-param="' + esc(field.path) + '">加入分段表</label></div>' + control + note + '</div>';
    }
    const wrapper = field.rows ? "div" : "label";
    return '<' + wrapper + ' class="qs-parameter-field"><span>' + esc(label) + '</span>' + control + note + '</' + wrapper + '>';
  }

  function groupParameterCards(sections) {
    const models = new Map();
    const monitors = new Map(sections.flat().filter(function (field) {
      return field.path.endsWith(".early_stopping_monitor");
    }).map(function (field) { return [field.path.slice(0, -"_monitor".length), field]; }));
    const switches = new Set(sections.flat().map(function (field) { return field.path; }));
    return sections.map(function (fields) {
      return fields.flatMap(function (field) {
        const monitor = monitors.get(field.path);
        if (monitor) return [{earlyStopping:field, monitor}];
        if (field.path.endsWith(".early_stopping_monitor") && switches.has(field.path.slice(0, -"_monitor".length))) return [];
        const match = /^((?:.+\.)?(?:model|models\.\d+))\.(name|variant|weights)$/.exec(field.path);
        if (!match) return [{field}];
        const prefix = match[1];
        if (models.has(prefix)) {
          models.get(prefix).fields[match[2]] = field;
          return [];
        }
        const model = {prefix, fields:{[match[2]]:field}};
        models.set(prefix, model);
        return [model];
      });
    });
  }

  function renderParameterCard(card, segmentablePaths) {
    if (card.earlyStopping) {
      const owner = card.earlyStopping;
      return '<fieldset class="qs-model-card"><legend>早停</legend>' +
        renderParameterField(owner, false) + '<div data-qs-early-monitor="' + esc(owner.path) + '"' +
        (parameterValue(owner) ? '' : ' hidden') + '>' + renderParameterField(card.monitor, false) + '</div></fieldset>';
    }
    if (card.field) return renderParameterField(card.field, segmentablePaths.has(card.field.path));
    const parent = card.prefix.replace(/\.?model$/, "");
    const stage = trainingStageName(parent + ".epochs");
    const title = stage || ({ "dld.feature_extractor":"特征提取器" })[parent] || (parent ? card.prefix : "模型");
    const labels = {name:"模型架构", variant:"结构版本", weights:"初始权重"};
    const controls = Object.keys(labels).map(function (key) {
      return card.fields[key] ? renderParameterField(card.fields[key], false, labels[key]) : "";
    }).join("");
    return '<fieldset class="qs-model-card" data-qs-model="' + esc(card.prefix) + '"><legend>' + esc(title) + '</legend>' + controls + '</fieldset>';
  }

  function splitAllocationText() {
    const policy = state.planSchema?.validation_policy;
    if (policy && policy.source !== "training_pool" && !state.parameterDraft._repartitionValidation) {
      return "保留当前方案的验证划分（" + policy.source + "）；这里不按训练池估算样本归属。";
    }
    const total = Number(state.dataset?.training_pool_size ?? state.dataset?.train_size);
    const fields = state.planSchema?.fields || [];
    const validation = fields.find(function (field) { return ["data.num_val", "warmup.noisy_validation_size", "data.validation_size"].includes(field.path); });
    if (!validation || !Number.isInteger(total) || total <= 0) return "";
    const heldOut = Number(parameterValue(validation));
    const trustedField = fields.find(function (field) { return field.path === "data.num_clean"; });
    const trusted = trustedField ? Number(parameterValue(trustedField)) : 0;
    if (![heldOut, trusted].every(function (value) { return Number.isInteger(value) && value >= 0; }) || heldOut + trusted >= total) {
      return "划分数量不合法：必须为非负整数，并至少留下一个训练样本。";
    }
    return "原始训练池 " + total + "：训练 " + (total - heldOut - trusted) + "，验证 " + heldOut + (trustedField ? "，干净参考 " + trusted : "") + "。独立测试集保持不变。";
  }
  function scheduleGroups(fields) {
    const groups = [];
    fields.filter(function (field) { return field.editable && field.path.endsWith(".name") && (field.path === "scheduler.name" || field.path.includes(".scheduler.")); }).forEach(function (nameField) {
      const prefix = nameField.path.slice(0, -5);
      groups.push({prefix:prefix, fields:fields.filter(function (field) { return field.visible !== false && field.path.startsWith(prefix + "."); })});
    });
    return groups;
  }
  function renderTrainingTimeline(fields) {
    const stages = {
      t_revision: [
        ["初始分类器", "用带噪标签训练，供噪声矩阵估计使用", "t_revision.stage1.epochs"],
        ["估计噪声矩阵", "由模型预测估计", null],
        ["校正分类器", "固定噪声矩阵，使用校正损失训练", "t_revision.classifier_initialization.epochs"],
        ["联合修正", "同时更新分类器与噪声矩阵修正量", "t_revision.revision.epochs"],
      ],
      dual_t: [
        ["初始模型", "学习带噪标签", "posterior_stage.epochs"],
        ["估计噪声矩阵", "计算转移关系", null],
        ["最终模型", "使用估计矩阵训练", "final_stage.epochs"],
      ],
      pcse: [
        ["准备特征模型", "训练或加载模型", "pretraining_stage.epochs"],
        ["估计噪声矩阵", "学习转移关系", "transition_stage.epochs"],
        ["提取特征与统计", "建立校正信息", null],
        ["集成训练", "组合阶段结果", "ensemble_stage.epochs"],
      ],
      dividemix: [
        ["双模型预热", "分别训练两个模型", "dividemix.warmup.epochs"],
        ["协同训练", "划分样本并互相指导", "dividemix.training.epochs"],
      ],
    }[state.planSchema?.method];
    if (!stages || stages.filter(function (stage) { return stage[2] && fields.some(function (field) { return field.path === stage[2]; }); }).length < 2) return "";
    const cards = stages.map(function (stage, index) {
      const field = fields.find(function (item) { return item.path === stage[2]; });
      const mode = state.planSchema.method === "pcse" && stage[2] === "pretraining_stage.epochs"
        ? fields.find(function (item) { return item.path === "pretraining_stage.mode"; }) : null;
      const count = field && (!mode || parameterValue(mode) === "train") ? Number(parameterValue(field)) : null;
      const duration = Number.isFinite(count) && count > 0 ? count + " 轮" : "自动";
      return '<li><span class="qs-stage-number">' + (index + 1) + '</span><strong>' + esc(trainingStageName(stage[2]) || stage[0]) + '</strong><span class="qs-stage-duration">' + esc(duration) + '</span><small>' + esc(stage[1]) + '</small></li>';
    }).join("");
    return '<section class="qs-stage-timeline" aria-label="训练时间轴"><h4>训练时间轴</h4><ol>' + cards + '</ol></section>';
  }
  function scheduleValue(field) {
    return field ? parameterValue(field) : null;
  }
  function scheduleMilestones(field) {
    const value = scheduleValue(field);
    if (Array.isArray(value)) return value.map(Number);
    try { const parsed = JSON.parse(value); return Array.isArray(parsed) ? parsed.map(Number) : []; } catch (_) { return []; }
  }
  function scheduleExplicitRates(field) {
    const value = scheduleValue(field);
    if (Array.isArray(value)) return value.map(Number);
    if (value == null) return null;
    try { const parsed = JSON.parse(value); return Array.isArray(parsed) ? parsed.map(Number) : null; } catch (_) { return null; }
  }
  function scheduleBaseField(prefix, allFields) {
    const before = prefix === "scheduler" ? "" : prefix.split(".scheduler")[0] + ".";
    const after = prefix.includes(".scheduler.") ? prefix.split(".scheduler.")[1] + "." : "";
    return allFields.find(function (field) { return field.path === before + "optimizer." + after + "lr"; }) ||
      allFields.find(function (field) { return field.path.startsWith(before + "optimizer.") && field.path.endsWith("_lr"); });
  }
  function scheduleBudgetField(group, fields) {
    if (state.planSchema?.method === "dividemix" && group.prefix === "scheduler") {
      const epochs = path => Number(scheduleValue(fields.find(field => field.path === path))) || 0;
      return {path:"schedule_total_epochs", value:epochs("dividemix.warmup.epochs") + epochs("dividemix.training.epochs")};
    }
    const stage = group.prefix === "scheduler" ? "" : group.prefix.split(".scheduler")[0] + ".";
    if (group.fields.some(function (field) { return field.path === group.prefix + ".step_milestones"; })) {
      const steps = fields.find(function (field) { return field.path === "trainer.max_steps"; });
      if (Number(scheduleValue(steps)) > 0) return steps;
    }
    const paths = stage
      ? [stage + "epochs", stage + "training.epochs", stage + "trainer.epochs", "trainer.epochs"]
      : [state.planSchema?.method + ".training.epochs", "trainer.epochs"];
    for (const path of paths) {
      const field = fields.find(function (item) { return item.path === path; });
      if (field) return field;
    }
    return null;
  }
  function scheduleEnabled(group) {
    const name = String(scheduleValue(group.fields.find(function (field) { return field.path === group.prefix + ".name"; })) || "none");
    const steps = group.fields.find(function (field) { return field.path === group.prefix + ".step_milestones"; });
    return steps ? scheduleMilestones(steps).length > 0 : name !== "none";
  }
  function setScheduleEnabled(prefix, enabled) {
    const fields = state.planSchema?.fields || [];
    const find = function (suffix) { return fields.find(function (field) { return field.path === prefix + "." + suffix; }); };
    const nameField = find("name");
    const milestones = find("step_milestones") || find("milestones");
    const explicitField = find("lr_values");
    if (!nameField) return;
    if (!enabled && nameField.choices?.length && !nameField.choices.some(option => option.value === "none")) return;
    if (!enabled) {
      state.scheduleStash[prefix] = {
        name: String(scheduleValue(nameField) || "none"),
        milestones: milestones ? scheduleMilestones(milestones) : null,
        rates: explicitField ? scheduleExplicitRates(explicitField) : null,
      };
      state.parameterDraft[nameField.path] = "none";
      if (explicitField) state.parameterDraft[explicitField.path] = null;
      if (milestones?.path.endsWith("step_milestones")) state.parameterDraft[milestones.path] = "[]";
      return;
    }
    const saved = state.scheduleStash[prefix];
    if (milestones?.path.endsWith("step_milestones")) {
      state.parameterDraft[milestones.path] = JSON.stringify(saved?.milestones ?? milestones.value ?? []);
      state.parameterDraft[nameField.path] = saved?.name ?? "none";
    } else {
      state.parameterDraft[nameField.path] = saved?.name && saved.name !== "none" ? saved.name :
        nameField.value !== "none" ? nameField.value : nameField.choices?.find(option => option.value !== "none")?.value;
    }
    if (explicitField && saved?.rates != null) state.parameterDraft[explicitField.path] = JSON.stringify(saved.rates);
    if (enabled) setScheduleMode(prefix, state.parameterDraft[nameField.path]);
  }
  function scheduleModeFields(name, stepBased = false, fields = []) {
    if (stepBased) return ["step_milestones", "gamma", "lr_values"];
    const active = ({none:[], multistep:["milestones", "gamma", "lr_values"], cosine:["t_max", "eta_min"],
      linear_after:["start_epoch", "end_epoch", "decay_start"],
      linear_decay:["start_epoch", "end_epoch", "initial_lr", "final_lr", "beta1_before", "beta1_after"],
      step:["step_size", "gamma"]})[name] || [];
    // Existing Adam beta phases are independent of the LR curve in these runners.
    return name !== "none" && fields.some(field => field.path.endsWith(".beta1_before"))
      ? [...new Set([...active, "start_epoch", "beta1_before", "beta1_after"])] : active;
  }
  function setScheduleMode(prefix, name) {
    const fields = (state.planSchema?.fields || []).filter(field => field.path.startsWith(prefix + "."));
    const nameField = fields.find(field => field.path === prefix + ".name");
    if (!nameField || (nameField.choices?.length && !nameField.choices.some(choice => choice.value === name))) return;
    const active = new Set(scheduleModeFields(name, fields.some(field => field.path.endsWith(".step_milestones")), fields));
    state.parameterDraft[nameField.path] = name;
    for (const field of fields) {
      const suffix = field.path.slice(prefix.length + 1);
      if (active.has(suffix)) {
        if (field.virtual && !Object.prototype.hasOwnProperty.call(state.parameterDraft, field.path)) {
          state.parameterDraft[field.path] = field.kind === "list" && field.value != null ? JSON.stringify(field.value) : field.value;
        }
      }
    }
  }
  function renderContinuousSchedule(group, allFields, name, baseField, budget) {
    if (!baseField || !["linear_after", "linear_decay", "cosine"].includes(name)) return null;
    const lookup = new Map(group.fields.map(field => [field.path, field]));
    const field = suffix => lookup.get(group.prefix + "." + suffix);
    const linear = name !== "cosine";
    const warmup = !linear && state.planSchema?.method === "fine"
      ? Number(scheduleValue(allFields.find(item => item.path === "fine.warmup_epochs"))) || 0 : 0;
    const startField = linear ? field("start_epoch") || field("decay_start") : null;
    const endField = !linear && state.planSchema?.method === "fine"
      ? {...field("t_max"), value:Math.max(1, budget - warmup)} : linear ? field("end_epoch") : field("t_max");
    const start = startField ? Number(scheduleValue(startField)) : warmup;
    const end = endField ? Number(scheduleValue(endField)) + warmup : budget;
    const finalField = linear ? field("final_lr") : field("eta_min");
    const before = linear ? field("beta1_before") : null;
    const after = linear ? field("beta1_after") : null;
    const handled = new Set([startField, endField, finalField, before, after, field("initial_lr")].filter(Boolean).map(f => f.path));
    function editor(f, label, fallback = 0) {
      if (!f) return '<span>' + esc(fallback) + '</span>';
      return '<input aria-label="' + esc(label) + '" type="number" min="0" step="' + (f.number_type === "integer" ? '1' : 'any') + '" data-qs-param="' + esc(f.path) + '" value="' + esc(scheduleValue(f)) + '"' + (f.editable ? '' : ' disabled') + '>';
    }
    const points = linear || warmup ? [start, end] : [end];
    const ticks = points.map(point => '<span class="qs-schedule-tick" style="left:' + Math.max(0, Math.min(100, 100 * point / budget)) + '%" title="第 ' + esc(point) + ' 轮"></span>').join("");
    const headers = linear ? '<th scope="col">恒定阶段：0—' + esc(start) + ' 轮<label>开始下降（轮）' + editor(startField, '开始下降轮次', start) + '</label></th><th scope="col">线性下降：' + esc(start) + '—' + esc(end) + ' 轮<label>下降结束（轮）' + editor(endField, '下降结束轮次', end) + '</label></th>' :
      '<th scope="col">余弦下降：' + esc(start) + '—' + esc(end) + ' 轮<label>下降周期（轮）' + editor(endField, '余弦下降周期', end) + '</label></th>';
    const rate = linear ? '<td>' + editor(baseField, '起始学习率') + '</td><td>从起始值连续下降至 ' + editor(finalField, '终点学习率', 0) + '</td>' :
      '<td><label>起点' + editor(baseField, '起始学习率') + '</label><label>终点' + editor(finalField, '终点学习率', 0) + '</label></td>';
    const beta = before || after ? '<tr><th scope="row">Adam β₁</th><td>' + editor(before, '下降前 Adam beta1') + '</td><td>' + editor(after, '下降后 Adam beta1') + '</td></tr>' : '';
    return {handled:handled, html:'<div class="qs-schedule-track"><span>0</span><div class="qs-schedule-bar">' + ticks + '</div><span>' + esc(budget) + '</span></div><div class="qs-segment-table-wrap"><table class="qs-segment-table" data-qs-continuous="' + esc(name) + '"><thead><tr><th scope="col">参数 / 阶段</th>' + headers + '</tr></thead><tbody><tr><th scope="row">学习率</th>' + rate + '</tr>' + beta + '</tbody></table></div><p class="helper">' +
      (linear ? '边界控制开始和结束轮次；下降区间内学习率连续线性变化。' : '学习率在整个下降周期内按余弦曲线连续变化。') +
      (!linear && end < budget ? ' 到达最低点后若继续训练，学习率会回升。' : '') +
      (before || after ? ' Adam β₁ 在开始下降时切换。' : '') + '</p>'};
  }
  function renderScheduleControl(group, allFields, compact = false) {
    const lookup = new Map(group.fields.map(function (field) { return [field.path, field]; }));
    const prefix = group.prefix;
    const nameField = lookup.get(prefix + ".name");
    const name = String(scheduleValue(nameField) || "none");
    const milestoneField = lookup.get(prefix + ".step_milestones") || lookup.get(prefix + ".milestones");
    const milestones = scheduleMilestones(milestoneField);
    const stepBased = Boolean(milestoneField && milestoneField.path.endsWith("step_milestones"));
    const enabled = scheduleEnabled(group);
    const baseField = scheduleBaseField(prefix, allFields);
    const baseRate = Number(scheduleValue(baseField));
    const gammaField = lookup.get(prefix + ".gamma");
    const gamma = Number(scheduleValue(gammaField) ?? 0.1);
    const explicitField = lookup.get(prefix + ".lr_values");
    const explicitRates = scheduleExplicitRates(explicitField);
    const canSegment = Boolean(baseField?.editable && (explicitField?.editable || gammaField?.editable));
    const budgetField = scheduleBudgetField(group, allFields);
    const budget = Number(scheduleValue(budgetField)) || Math.max(1, ...milestones);
    const stageName = trainingStageName(budgetField?.path);
    const component = ({classifier:"分类器", transition:"转移矩阵", direction:"方向网络", noise:"噪声网络"})[prefix.split(".scheduler.")[1]];
    const shortTitle = stageName ? stageName + (component ? " " + component : "") : prefix === "scheduler" ? "主模型" : prefix.replace(/\.scheduler(\.|$)/, " ").replaceAll("_", " ");
    const title = shortTitle + "学习率阶段";
    const budgetSummary = budgetField ? '<p class="helper" data-qs-budget="' + esc(budgetField.path) + '">' + esc(trainingBudgetLabel(budgetField)) + '：' + esc(scheduleValue(budgetField)) + '</p>' : '';
    const modeLabel = !enabled ? "固定学习率" : name === "multistep" ? "按节点变化" : name === "cosine" ? "余弦下降" : ["linear_after", "linear_decay"].includes(name) ? "线性下降" : "学习率变化";
    const budgetStatus = budgetField ? " / " + scheduleValue(budgetField) + (budgetField.path.endsWith("max_steps") ? " 步" : " 轮") : "";
    const allowedModes = (nameField.choices || [{value:name}]).map(option => option.value).filter(value => value !== "none");
    const mode = stepBased ? '<p class="helper">按累计更新步数在指定节点切换学习率。</p>' : '<label class="qs-schedule-mode">变化方式<select data-qs-param="' + esc(nameField.path) + '">' + allowedModes.map(function (item) { return '<option value="' + esc(item) + '"' + (item === name ? ' selected' : '') + '>' + esc(({multistep:explicitField ? "按节点设置学习率" : "到节点后按倍率调整",cosine:"余弦下降",linear_after:"指定轮次后线性下降",linear_decay:"线性下降",step:"固定间隔衰减"})[item] || item) + '</option>'; }).join("") + '</select></label>';
    const showNodes = stepBased || name === "multistep";
    const ticks = (showNodes ? milestones : []).map(function (point, index) {
      const position = Math.max(0, Math.min(100, 100 * point / budget));
      return '<span class="qs-schedule-tick" style="left:' + position + '%" title="' + esc((stepBased ? "第 " + point + " 步" : "第 " + point + " 轮")) + '"></span>';
    }).join("");
    const segmented = Boolean(canSegment && state.segmentedPaths[baseField.path] !== false);
    const columns = milestones.map(function (point, index) {
      const rate = explicitRates?.[index] ?? (Number.isFinite(baseRate) && Number.isFinite(gamma) ? Number((baseRate * Math.pow(gamma, index + 1)).toPrecision(7)) : "");
      return {point:point, index:index, rate:rate};
    });
    const segmentTable = showNodes && milestoneField ? '<div class="qs-segment-table-wrap"><table class="qs-segment-table"><thead><tr><th scope="col">参数 / 阶段</th><th scope="col">初始段</th>' + columns.map(function (column) {
      return '<th scope="col"><label>节点 ' + (column.index + 1) + '（' + (stepBased ? '步' : '轮') + '）<input type="number" min="1" step="1" data-qs-schedule-milestone="' + esc(prefix) + '" data-index="' + column.index + '" value="' + esc(column.point) + '"></label><button type="button" class="secondary" data-qs-schedule-remove="' + esc(prefix) + '" data-index="' + column.index + '">移除节点</button></th>';
    }).join("") + '</tr></thead><tbody><tr><th scope="row">' + (canSegment ? '<label class="qs-segment-choice"><input type="checkbox" data-qs-segment-param="' + esc(baseField.path) + '"' + (segmented ? ' checked' : '') + '>学习率</label>' : '学习率') + '</th>' + (segmented ? '<td><input aria-label="初始段学习率" type="number" min="0" step="any" data-qs-param="' + esc(baseField.path) + '" value="' + esc(scheduleValue(baseField)) + '"></td>' + columns.map(function (column) {
      return '<td><input aria-label="节点 ' + (column.index + 1) + ' 后学习率" type="number" min="0" step="any" data-qs-schedule-rate="' + esc(prefix) + '" data-index="' + column.index + '" value="' + esc(column.rate) + '"></td>';
    }).join("") : '<td colspan="' + (columns.length + 1) + '" class="qs-segment-placeholder">学习率仍在下方编辑；勾选后移入此表，按阶段查看和调整。</td>') + '</tr></tbody></table></div><p class="helper">' + (segmented ? explicitField ? '表中是各段实际学习率；默认值来自当前论文配置，每一格都可以独立修改。' : '本方法的节点共用一个衰减倍率，修改一格会联动其他节点。' : '这里只切换学习率的编辑位置；若要关闭分段，请取消上方“启用分段学习率”。') + '</p>' : '';
    const continuous = renderContinuousSchedule(group, allFields, name, baseField, budget);
    const activeFields = new Set(scheduleModeFields(name, stepBased, group.fields));
    const otherFields = group.fields.filter(function (field) { return activeFields.has(field.path.slice(prefix.length + 1)) && ![nameField.path, milestoneField?.path, explicitField?.path].includes(field.path) && !(showNodes && field.path === gammaField?.path) && !continuous?.handled.has(field.path); });
    const canDisable = nameField.choices?.some(option => option.value === "none");
    const toggle = '<label class="qs-schedule-switch"><input type="checkbox" data-qs-schedule-toggle="' + esc(prefix) + '"' + (enabled ? ' checked' : '') + (canDisable ? '' : ' disabled') + '>动态学习率</label>';
    return (compact ? '<div class="qs-schedule qs-schedule-compact" data-schedule="' + esc(prefix) + '"><div class="qs-schedule-compact-head"><button type="button" class="qs-schedule-expand" data-qs-schedule-expand="' + esc(prefix) + '" aria-expanded="' + Boolean(state.expandedSchedules[prefix]) + '"><span class="qs-schedule-arrow" aria-hidden="true">' + (state.expandedSchedules[prefix] ? '▾' : '▸') + '</span><strong>' + esc(shortTitle) + ' 学习率</strong><span class="qs-schedule-status">' + esc(modeLabel + budgetStatus) + '</span></button>' + toggle + '</div><div class="qs-schedule-body"' + (state.expandedSchedules[prefix] ? '' : ' hidden') + '>' : '<section class="qs-schedule" data-schedule="' + esc(prefix) + '"><div class="qs-schedule-head"><strong>' + esc(title) + '</strong>' + toggle + '</div>') +
      budgetSummary + (!canDisable ? '<p class="helper">此阶段的学习率变化方式由训练端固定，不能在这里切换。</p>' : '') + (enabled ? mode +
        (continuous ? continuous.html : (!showNodes && baseField?.editable ? '<div class="qs-parameter-grid">' + renderParameterField(baseField, false) + '</div>' : '')) +
        (showNodes ? '<div class="qs-schedule-track"><span>0</span><div class="qs-schedule-bar">' + ticks + '</div><span>' + esc(budget) + '</span></div>' : '') +
        (showNodes && milestoneField ? segmentTable + '<button type="button" class="secondary" data-qs-schedule-add="' + esc(prefix) + '">添加节点</button>' : continuous ? '' : '<p class="helper">当前方式不使用额外节点。</p>') +
        (showNodes && gammaField && !explicitField ? '<p class="helper">当前默认倍率：' + esc(gamma) + '；各节点共用此倍率。</p>' : '') +
        (otherFields.length ? '<div class="qs-parameter-grid">' + otherFields.map(function (field) {
          const betaBoundary = field.path.endsWith(".start_epoch") && !["linear_after", "linear_decay"].includes(name) && group.fields.some(item => item.path.endsWith(".beta1_before"));
          return renderParameterField(betaBoundary ? {...field, note:"Adam β₁ 的切换轮次；此后使用后段系数。"} : field, false);
        }).join("") + '</div>' : '') :
        '<p class="helper">学习率保持本阶段的起始值；训练阶段仍会执行。</p>') + (compact ? '</div></div>' : '</section>');
  }
  function renderPlanParameters() {
    if (state.parameterError) return '<div class="qs-feedback qs-error">参数读取失败：' + esc(state.parameterError) + '</div>';
    if (!state.planSchema) return '<p class="helper">正在加载当前运行配置的参数…</p>';
    // Dataset, noise and the single experiment seed are controlled in the
    // earlier steps; never present duplicate editors for the same setting.
    const fields = (state.planSchema.fields || []).filter(function (field) { return field.visible !== false && !isQuickStartInput(field.path); });
    const maxSteps = fields.find(function (field) { return field.path === "trainer.max_steps"; });
    const stepBudget = state.planSchema.method === "l2rw" && Number(scheduleValue(maxSteps)) > 0;
    const unusedBudgetPaths = new Set(stepBudget ? ["trainer.epochs"] : ["trainer.max_steps"]);
    const schedules = scheduleGroups(fields);
    const movedPaths = new Set();
    for (const group of schedules) {
      if (!scheduleEnabled(group)) continue;
      const name = scheduleValue(group.fields.find(function (field) { return field.path === group.prefix + ".name"; }));
      const hasNodes = name === "multistep" || group.fields.some(function (field) { return field.path === group.prefix + ".step_milestones"; });
      const base = scheduleBaseField(group.prefix, fields);
      if (!hasNodes && base?.editable) movedPaths.add(base.path);
    }
    const schedulePaths = new Set(schedules.flatMap(function (group) { return group.fields.map(function (field) { return field.path; }); }));
    const segmentablePaths = new Set(schedules.flatMap(function (group) {
      if (!scheduleEnabled(group)) return [];
      const name = String(scheduleValue(group.fields.find(function (field) { return field.path === group.prefix + ".name"; })) || "none");
      const hasNodes = group.fields.some(function (field) { return field.path === group.prefix + ".step_milestones" || field.path === group.prefix + ".milestones"; });
      const gamma = group.fields.find(function (field) { return field.path === group.prefix + ".gamma"; });
      const explicit = group.fields.find(function (field) { return field.path === group.prefix + ".lr_values"; });
      const base = scheduleBaseField(group.prefix, fields);
      return hasNodes && (explicit?.editable || gamma?.editable) && base?.editable && (name === "multistep" || group.fields.some(function (field) { return field.path === group.prefix + ".step_milestones"; })) ? [base.path] : [];
    }));
    const regular = fields.filter(function (field) { return !unusedBudgetPaths.has(field.path) && !movedPaths.has(field.path) && !schedulePaths.has(field.path) && !(segmentablePaths.has(field.path) && state.segmentedPaths[field.path] !== false); });
    const [defaults, advanced, restricted] = groupParameterCards([
      regular.filter(function (field) { return field.display_group === "default"; }),
      regular.filter(function (field) { return field.display_group === "advanced"; }),
      fields.filter(function (field) { return field.display_group === "restricted" && !schedulePaths.has(field.path); })
    ]);
    const renderCard = function (card) { return renderParameterCard(card, segmentablePaths); };
    const changed = Object.keys(state.parameterDraft).length > 0;
    const timeline = renderTrainingTimeline(fields);
    const schedulePlan = schedules.length ? '<div class="qs-training-plan"><h4>模型训练计划 · 学习率设置</h4>' + (timeline ? '<p class="helper">各阶段独立设置；关闭变化后仍会训练。</p>' : '') + schedules.map(function (group) { return renderScheduleControl(group, fields, Boolean(timeline)); }).join("") + '</div>' : '';
    const inputSpec = state.planSchema.input_spec_suggestions;
    const suggestions = inputSpec && Object.keys(inputSpec).length
      ? '<p class="helper">Dataset input suggestions (not applied): ' + esc(JSON.stringify(inputSpec)) + '</p>' : '';
    const splitChoice = ["fold", "noisy validation manifest"].includes(state.planSchema.validation_policy?.source) ? "" :
      '<label class="helper"><input type="checkbox" id="qs-repartition-validation"' +
      (state.parameterDraft._repartitionValidation ? ' checked' : '') + '> 从原训练池重新划分验证集（不选择则保留当前方案的划分）</label>';
    return '<div class="qs-parameter-panel">' + suggestions + splitChoice + timeline + schedulePlan + '<h4>可修改的训练参数</h4><p class="helper" data-qs-split-summary>' + esc(splitAllocationText()) + '</p><div class="qs-parameter-grid">' + defaults.map(renderCard).join("") + '</div>' +
      (advanced.length ? '<details class="qs-parameter-advanced"><summary>高级参数（' + advanced.length + '）</summary><div class="qs-parameter-grid">' + advanced.map(renderCard).join("") + '</div></details>' : '') +
      (restricted.length ? '<details class="qs-parameter-advanced"><summary>禁止在 Web 修改的专属参数（' + restricted.length + '）</summary><p class="helper">这些值由配置契约固定；此处仅供查看。</p><div class="qs-parameter-grid">' + restricted.map(renderCard).join("") + '</div></details>' : '') +
      (changed ? '<p class="qs-feedback qs-warning">参数已修改，仅写入本次配置；不会改动论文原始 YAML。开始前会验证这份配置。</p>' : '') + '</div>';
  }

  function quickStartSteps() {
    const steps = [{id:"dataset", label:"数据集", render:renderDataset}];
    if (state.dataset && state.noise) steps.push({id:"noise", label:"标签噪声", render:renderNoise});
    if (state.dataset && state.noise && state.methods.length) steps.push({id:"methods", label:"方法兼容性", render:renderMethods});
    if (state.plan) {
      steps.push({id:"plan", label:"运行计划", render:renderPlan});
      steps.push({id:"review", label:"检查与确认", render:renderReview});
    }
    return steps;
  }

  function quickStartStepIndex(id, steps) {
    return (steps || quickStartSteps()).findIndex(function (step) { return step.id === id; });
  }

  function quickStartCanAdvance(step) {
    if (!step) return false;
    if (step.id === "dataset") return Boolean(state.dataset || state.path.trim());
    if (step.id === "noise") return Boolean(state.noise) && (!state.noise.requires_confirmation || state.labelsConfirmed);
    if (step.id === "methods") return Boolean(state.selectedPaperId && state.plan);
    if (step.id === "plan") return Boolean(state.plan?.status === "ready" && state.planSchema && !state.parameterError);
    return false;
  }

  function renderQuickStartCarousel() {
    const steps = quickStartSteps();
    if (!steps.length) return "";
    state.currentStep = Math.max(0, Math.min(Number(state.currentStep) || 0, steps.length - 1));
    const active = steps[state.currentStep];
    const progress = steps.map(function (step, index) {
      const disabled = index > state.currentStep && !quickStartCanAdvance(steps[index - 1]);
      return '<button type="button" class="qs-carousel-dot' + (index === state.currentStep ? ' active' : '') + '" data-qs-step="' + index + '"' + (disabled ? ' disabled' : '') + ' aria-label="第 ' + (index + 1) + ' 步：' + esc(step.label) + '">' + (index + 1) + '<span>' + esc(step.label) + '</span></button>';
    }).join('<span class="qs-carousel-connector" aria-hidden="true"></span>');
    const previousDisabled = state.currentStep === 0;
    const nextDisabled = state.loading || (active.id !== "dataset" && state.currentStep >= steps.length - 1) || !quickStartCanAdvance(active);
    return '<div class="qs-carousel" aria-label="Quick Start 步骤导航"><div class="qs-carousel-slide" aria-live="polite"><div class="qs-carousel-card"><div class="qs-carousel-nav"><button type="button" id="qs-prev" class="secondary"' + (previousDisabled ? ' disabled' : '') + '>&lt; 上一步</button><div class="qs-carousel-progress">' + progress + '</div><button type="button" id="qs-next" class="primary"' + (nextDisabled ? ' disabled' : '') + '>下一步 &gt;</button></div>' + active.render() + '</div></div><div class="qs-carousel-position">' + (state.currentStep + 1) + ' / ' + steps.length + '</div></div>';
  }

  function renderNextActions() {
    if (!context || !context.compact) return "";
    const intro = state.dataset
      ? "数据集已登记并通过基础加载检查。使用下方步骤导航逐步确认标签噪声、论文方法兼容性和可执行训练计划。"
      : "先选择或登记数据集，然后按步骤完成标签噪声、方法兼容性和运行计划。";
    return '<section class="qs-step qs-next-actions"><h3>完整方法兼容性引导</h3><p>' + intro + '</p>' + renderQuickStartCarousel() + '</section>';
  }
  function render() {
    if (!panel || context?.isActive?.() === false) return;
    if (state.dataset && context && context.datasetReady) context.datasetReady(state.dataset);
    if (context && context.paperSelected) context.paperSelected(state.methods.find(function (item) { return item.paper_id === state.selectedPaperId; }) || null);
    const compact = Boolean(context && context.compact);
    const guidedFlow = compact ? renderNextActions() : renderNoise() + renderMethods() + renderPlan();
    panel.innerHTML = '<div class="qs-root' + (state.loading ? ' qs-is-loading' : '') + '">' + (compact ? '' : '<h2>Quick Start</h2>') + loadingMarkup() + (state.error ? '<div class="qs-feedback qs-error">' + esc(state.error) + '</div>' : "") + (state.selectedPaperId ? '<div id="qs-external-resources"></div>' : '') + (compact ? "" : renderDataset()) + guidedFlow + '</div>';
    if (window.trainingOutput) window.trainingOutput.refresh();
    const selectedResourceMethod = state.methods.find(function (item) { return item.paper_id === state.selectedPaperId; });
    if (selectedResourceMethod?.recipe_id) {
      const currentPlan = state.plan?.paper_id === state.selectedPaperId ? state.plan : null;
      const source = {recipe:currentPlan?.recipe_id || selectedResourceMethod.recipe_id, dataset:state.dataset.alias, paper_id:state.selectedPaperId, noise:JSON.stringify(state.noiseSelection)};
      if (state.plan?.paper_id === state.selectedPaperId && state.plan.generated_config_path) source.config_path = state.plan.generated_config_path;
      const paperId = state.selectedPaperId;
      mountExternalResources(document.getElementById("qs-external-resources"), source, function () {
        if (context?.openPaperDetails) context.openPaperDetails(paperId);
        else context?.switchModule?.("papers");
      }, function () { if (state.selectedPaperId === paperId) buildPlan(); }, true);
    }
    const path = document.getElementById("qs-path");
    path && path.addEventListener("input", function () {
      if (!changeDatasetPath(this.value, false)) { this.value = state.path; return; }
      panel.querySelector(".qs-dataset-card")?.remove();
      const next = document.getElementById("qs-next");
      if (next) next.disabled = state.loading || !state.path;
    });
    path && path.addEventListener("change", render);
    document.getElementById("qs-pick")?.addEventListener("click", pickPath);
    document.getElementById("qs-registered")?.addEventListener("change", function () {
      if (this.value && changeDatasetPath(this.value)) registerPath(state.path, null, true);
      else this.value = state.dataset?.path || "";
    });
    panel.querySelectorAll(".qs-candidate").forEach(function (button) { button.addEventListener("click", function () { registerPath(state.path, this.dataset.adapter); }); });
    document.getElementById("qs-noise")?.addEventListener("change", updateNoise);
    document.getElementById("qs-use-dataset-noise")?.addEventListener("click", function () {
      state.noiseSelection = datasetNoiseDefault(state.noise);
      invalidateMethodView();
      state.error = "";
      render();
    });
    document.getElementById("qs-add-noise")?.addEventListener("change", updateNoise);
    document.getElementById("qs-rate")?.addEventListener("change", updateNoise);
    document.getElementById("qs-rho-positive")?.addEventListener("change", updateNoise);
    document.getElementById("qs-rho-negative")?.addEventListener("change", updateNoise);
    document.getElementById("qs-transition-matrix")?.addEventListener("change", updateNoise);
    document.getElementById("qs-noise-path")?.addEventListener("change", updateNoise);
    const noisePicker = document.getElementById("qs-noise-pick");
    noisePicker?.addEventListener("mousedown", function (event) { event.preventDefault(); });
    noisePicker?.addEventListener("click", async function () {
      try {
        const input = document.getElementById("qs-noise-path");
        const result = await post("/api/picker", {mode:"open_file", kind:"all", initial:input?.value || ""}, "正在打开文件选择器…");
        const current = document.getElementById("qs-noise-path");
        if (!result.cancelled && result.path && current) {
          current.value = result.path;
          updateNoise();
        }
      } catch (error) {
        state.error = String(error.message || error);
        render();
      }
    });
    document.getElementById("qs-seed")?.addEventListener("change", updateNoise);
    document.getElementById("qs-native-rate-status")?.addEventListener("change", function () { state.nativeRateMode = this.value; render(); });
    document.getElementById("qs-save-native-rate")?.addEventListener("click", saveNativeRate);
    document.getElementById("qs-open-dataset-facts")?.addEventListener("click", function () { context?.switchModule?.("data"); });
    document.getElementById("qs-confirm-labels")?.addEventListener("click", async function () { state.labelsConfirmed = true; render(); if (state.pendingPaper) await continuePendingPaper(); });
    document.getElementById("qs-methods-panel")?.addEventListener("toggle", function () { state.methodListExpanded = this.open; });
    document.getElementById("qs-prev")?.addEventListener("click", function () { state.currentStep = Math.max(0, state.currentStep - 1); render(); });
    document.getElementById("qs-next")?.addEventListener("click", advanceQuickStart);
    document.getElementById("qs-repartition-validation")?.addEventListener("change", function () {
      if (this.checked) state.parameterDraft._repartitionValidation = true;
      else delete state.parameterDraft._repartitionValidation;
      render();
    });
    panel.querySelectorAll(".qs-carousel-dot").forEach(function (button) { button.addEventListener("click", function () { const target = Number(this.dataset.qsStep); if (!this.disabled) { state.currentStep = target; if (quickStartSteps()[target].id === "review") reviewPlan(); else render(); } }); });
    panel.querySelectorAll(".qs-method-card").forEach(function (button) { button.addEventListener("click", function () { const item = state.methods.find(function (entry) { return entry.paper_id === button.dataset.paper; }); if (!item || !["ready", "needs_input"].includes(item.status) || state.selectedPaperId === this.dataset.paper || !confirmConfigurationChange()) return; state.selectedPaperId = this.dataset.paper; state.methodInputs = {}; state.plan = null; state.review = null; state.planSchema = null; state.parameterDraft = {}; state.segmentedPaths = {}; state.scheduleStash = {}; state.methodListExpanded = false; render(); buildPlan(); }); });
    panel.querySelectorAll(".qs-required-input").forEach(function (input) { input.addEventListener("input", function () { state.methodInputs[this.dataset.inputKey] = this.value; }); });
    document.getElementById("qs-back-to-noise")?.addEventListener("click", function () {
      const index = quickStartStepIndex("noise");
      if (index >= 0) state.currentStep = index;
      render();
      window.scrollConsoleToTop?.();
    });
    document.getElementById("qs-open-paper-resources")?.addEventListener("click", function () {
      if (context?.openPaperDetails) context.openPaperDetails(state.selectedPaperId);
      else context?.switchModule?.("papers");
    });
    bindPlanParameters(panel.querySelector(".qs-parameter-panel"));
    document.getElementById("qs-apply-inputs")?.addEventListener("click", buildPlan);
    document.getElementById("qs-run")?.addEventListener("click", function () { executePlan(); });
    if (renderedStep !== state.currentStep) {
      renderedStep = state.currentStep;
      window.scrollConsoleToTop?.();
    }
  }
  function refreshPlanParameters() {
    const editor = panel.querySelector(".qs-parameter-panel");
    if (!editor) return;
    const details = Array.from(editor.querySelectorAll("details"), item => item.open);
    const active = document.activeElement;
    const focusKey = item => [item.tagName, JSON.stringify(item.dataset), item.getAttribute("aria-label")].join("|");
    const key = active && editor.contains(active) ? focusKey(active) : null;
    const template = document.createElement("template");
    template.innerHTML = renderPlanParameters();
    const next = template.content.firstElementChild;
    editor.replaceWith(next);
    next.querySelectorAll("details").forEach((item, index) => { item.open = details[index] ?? false; });
    bindPlanParameters(next);
    if (key) Array.from(next.querySelectorAll("input, select, button, textarea, summary")).find(item => focusKey(item) === key)?.focus({preventScroll:true});
  }
  function bindPlanParameters(panel) {
    if (!panel) return;
    function markParameterEdited() {
      if (!panel.querySelector(":scope > .qs-feedback")) panel.insertAdjacentHTML("beforeend", '<p class="qs-feedback qs-warning">参数已修改，仅写入本次配置；不会改动论文原始 YAML。开始前会验证这份配置。</p>');
    }
    panel.querySelectorAll("[data-qs-param]").forEach(function (input) { input.addEventListener(input.tagName === "SELECT" ? "change" : "input", function () {
      window.parameterChoiceHelp.update(input);
      const path = this.dataset.qsParam;
      state.parameterDraft[path] = this.type === "checkbox" ? this.checked : this.value;
      const splitSummary = panel.querySelector("[data-qs-split-summary]");
      if (splitSummary) splitSummary.textContent = splitAllocationText();
      if (path === "data.preprocessing") {
        const explanation = panel.querySelector("[data-qs-preprocessing-note]");
        if (explanation) explanation.textContent = preprocessingExplanation(this.value);
      }
      const field = (state.planSchema?.fields || []).find(function (item) { return item.path === path; });
      for (const linkedPath of field?.linked_fields || []) {
        const linked = Array.from(panel.querySelectorAll("[data-qs-param]")).find(function (item) { return item.dataset.qsParam === linkedPath; });
        if (linked && !linked.disabled) {
          if (linked.type === "checkbox") linked.checked = input.checked;
          else linked.value = input.value;
          state.parameterDraft[linkedPath] = state.parameterDraft[path];
        }
      }
      markParameterEdited();
      for (const changed of [path, ...(field?.linked_fields || [])]) updateModelOptions(panel, changed);
      if (path.endsWith(".early_stopping")) {
        const monitor = Array.from(panel.querySelectorAll("[data-qs-early-monitor]")).find(node => node.dataset.qsEarlyMonitor === path);
        if (monitor) monitor.hidden = !this.checked;
      }
    }); });
    window.parameterListEditor.bind(panel, function (path) { return Array.from(panel.querySelectorAll('[data-qs-param]')).find(function (input) { return input.dataset.qsParam === path; }); });
    const budgetPaths = new Set(scheduleGroups(state.planSchema?.fields || []).map(function (group) { return scheduleBudgetField(group, state.planSchema.fields)?.path; }).filter(Boolean));
    for (const field of state.planSchema?.fields || []) {
      if (field.path.endsWith(".epochs") || /\.scheduler.*\.(start_epoch|end_epoch|decay_start|t_max)$/.test('.' + field.path)) budgetPaths.add(field.path);
    }
    budgetPaths.add("trainer.max_steps");
    panel.querySelectorAll("[data-qs-param]").forEach(function (input) {
      if (budgetPaths.has(input.dataset.qsParam)) input.addEventListener("change", refreshPlanParameters);
    });
    panel.querySelectorAll("[data-qs-segment-param]").forEach(function (checkbox) { checkbox.addEventListener("change", function () {
      state.segmentedPaths[this.dataset.qsSegmentParam] = this.checked;
      refreshPlanParameters();
    }); });
    panel.querySelectorAll("[data-qs-schedule-expand]").forEach(function (button) { button.addEventListener("click", function () {
      const prefix = this.dataset.qsScheduleExpand;
      state.expandedSchedules[prefix] = !state.expandedSchedules[prefix];
      refreshPlanParameters();
    }); });
    panel.querySelectorAll(".qs-schedule-mode select").forEach(function (select) { select.addEventListener("change", function () {
      setScheduleMode(this.dataset.qsParam.slice(0, -5), this.value);
      refreshPlanParameters();
    }); });
    function scheduleField(prefix, suffix) {
      return (state.planSchema?.fields || []).find(function (field) { return field.path === prefix + "." + suffix; });
    }
    function scheduleMilestoneField(prefix) {
      return scheduleField(prefix, "step_milestones") || scheduleField(prefix, "milestones");
    }
    function scheduleExplicitField(prefix) { return scheduleField(prefix, "lr_values"); }
    function currentScheduleRates(prefix) {
      const field = scheduleExplicitField(prefix);
      const explicit = scheduleExplicitRates(field);
      if (explicit) return explicit;
      const fields = state.planSchema?.fields || [];
      const base = Number(scheduleValue(scheduleBaseField(prefix, fields)));
      const gamma = Number(scheduleValue(scheduleField(prefix, "gamma")) ?? 0.1);
      return scheduleMilestones(scheduleMilestoneField(prefix)).map(function (_, index) {
        return Number((base * Math.pow(gamma, index + 1)).toPrecision(7));
      });
    }
    panel.querySelectorAll("[data-qs-schedule-toggle]").forEach(function (toggle) { toggle.addEventListener("change", function () {
      setScheduleEnabled(this.dataset.qsScheduleToggle, this.checked);
      if (this.checked) state.expandedSchedules[this.dataset.qsScheduleToggle] = true;
      refreshPlanParameters();
    }); });
    panel.querySelectorAll("[data-qs-schedule-milestone]").forEach(function (input) { input.addEventListener("change", function () {
      const field = scheduleMilestoneField(this.dataset.qsScheduleMilestone);
      if (!field) return;
      const milestones = scheduleMilestones(field);
      const explicitField = scheduleExplicitField(this.dataset.qsScheduleMilestone);
      const explicit = scheduleExplicitRates(explicitField);
      const value = Number(this.value);
      if (!Number.isInteger(value) || value < 1 || milestones.some(function (item, index) { return index !== Number(input.dataset.index) && item === value; })) {
        this.setCustomValidity("节点必须是正整数，且不能重复"); this.reportValidity(); return;
      }
      this.setCustomValidity("");
      milestones[Number(this.dataset.index)] = value;
      const ordered = milestones.map(function (point, index) { return {point:point, rate:explicit?.[index]}; }).sort(function (a, b) { return a.point - b.point; });
      state.parameterDraft[field.path] = JSON.stringify(ordered.map(function (item) { return item.point; }));
      if (explicitField && explicit) state.parameterDraft[explicitField.path] = JSON.stringify(ordered.map(function (item) { return item.rate; }));
      refreshPlanParameters();
    }); });
    panel.querySelectorAll("[data-qs-schedule-add]").forEach(function (button) { button.addEventListener("click", function () {
      const field = scheduleMilestoneField(this.dataset.qsScheduleAdd);
      if (!field) return;
      const milestones = scheduleMilestones(field);
      const explicitField = scheduleExplicitField(this.dataset.qsScheduleAdd);
      const explicit = scheduleExplicitRates(explicitField);
      const next = (milestones.length ? Math.max(...milestones) : 0) + 1;
      milestones.push(next);
      state.parameterDraft[field.path] = JSON.stringify(milestones);
      if (explicitField && explicit) state.parameterDraft[explicitField.path] = JSON.stringify(explicit.concat(explicit.at(-1) ?? Number(scheduleValue(scheduleBaseField(this.dataset.qsScheduleAdd, state.planSchema?.fields || [])))));
      refreshPlanParameters();
    }); });
    panel.querySelectorAll("[data-qs-schedule-remove]").forEach(function (button) { button.addEventListener("click", function () {
      const field = scheduleMilestoneField(this.dataset.qsScheduleRemove);
      if (!field) return;
      const milestones = scheduleMilestones(field);
      const explicitField = scheduleExplicitField(this.dataset.qsScheduleRemove);
      const explicit = scheduleExplicitRates(explicitField);
      milestones.splice(Number(this.dataset.index), 1);
      state.parameterDraft[field.path] = JSON.stringify(milestones);
      if (explicitField && explicit) { explicit.splice(Number(this.dataset.index), 1); state.parameterDraft[explicitField.path] = JSON.stringify(explicit); }
      refreshPlanParameters();
    }); });
    panel.querySelectorAll("[data-qs-schedule-rate]").forEach(function (input) { input.addEventListener("change", function () {
      const prefix = this.dataset.qsScheduleRate;
      const gammaField = scheduleField(prefix, "gamma");
      const explicitField = scheduleExplicitField(prefix);
      const group = scheduleGroups(state.planSchema?.fields || []).find(function (item) { return item.prefix === prefix; });
      if ((!gammaField && !explicitField) || !group) return;
      const before = prefix === "scheduler" ? "" : prefix.split(".scheduler")[0] + ".";
      const after = prefix.includes(".scheduler.") ? prefix.split(".scheduler.")[1] + "." : "";
      const baseField = (state.planSchema.fields || []).find(function (field) { return field.path === before + "optimizer." + after + "lr"; }) ||
        (state.planSchema.fields || []).find(function (field) { return field.path.startsWith(before + "optimizer.") && field.path.endsWith("_lr"); });
      const base = Number(scheduleValue(baseField));
      const rate = Number(this.value);
      if (!(base > 0 && rate > 0 && Number.isFinite(rate))) {
        this.setCustomValidity("节点后的学习率必须是正数，且起始学习率有效"); this.reportValidity(); return;
      }
      this.setCustomValidity("");
      if (explicitField) {
        const values = currentScheduleRates(prefix);
        values[Number(this.dataset.index)] = rate;
        state.parameterDraft[explicitField.path] = JSON.stringify(values);
        refreshPlanParameters();
        return;
      }
      state.parameterDraft[gammaField.path] = String(Math.pow(rate / base, 1 / (Number(this.dataset.index) + 1)));
      refreshPlanParameters();
    }); });
  }
  function loadPlanSchema(plan) {
    const signature = planRequestSignature();
    const current = function () { return state.plan?.plan_id === plan.plan_id && state.selectedPaperId === plan.paper_id && signature === planRequestSignature(); };
    const selected = state.methods.find(function (item) { return item.paper_id === plan.paper_id; });
    const source = plan.recipe_id ? "recipe=" + encodeURIComponent(plan.recipe_id) + "&quickstart_dataset=" + encodeURIComponent(state.dataset.alias)
      : plan.generated_config_path ? "path=" + encodeURIComponent(plan.generated_config_path) + "&recipe_hint=" + encodeURIComponent(selected?.recipe_id || "") : "";
    if (!source) return Promise.resolve();
    const datasetQuery = "&dataset_alias=" + encodeURIComponent(state.dataset?.alias || "");
    return readOnce("/api/config-schema?" + source + datasetQuery, "正在读取参数…").then(function (schema) {
      if (!current()) return;
      state.planSchema = schema;
      state.parameterError = "";
      render();
    }).catch(function (error) {
      if (!current()) return;
      state.parameterError = String(error.message || error);
      render();
    });
  }
  function parameterPatches(forReview = false) {
    const fields = state.planSchema?.fields || [];
    const patches = [];
    for (const field of fields) {
      const stageSwitch = field.kind === "boolean" && /\.(early_stopping|warmup_early_stopping)$/.test(field.path);
      const hasDraft = Object.prototype.hasOwnProperty.call(state.parameterDraft, field.path);
      if (!hasDraft && !stageSwitch) continue;
      if (!field.editable || field.visible === false || isQuickStartInput(field.path)) continue;
      const group = scheduleGroups(fields).find(group => field.path.startsWith(group.prefix + ".") && field.path !== group.prefix + ".name");
      if (group) {
        const name = scheduleValue(group.fields.find(item => item.path === group.prefix + ".name"));
        const stepBased = group.fields.some(item => item.path.endsWith(".step_milestones"));
        const active = scheduleModeFields(name, stepBased, group.fields);
        if (!active.includes(field.path.slice(group.prefix.length + 1))) continue;
      }
      const raw = hasDraft ? state.parameterDraft[field.path] : field.value;
      let value = raw;
      if (field.kind === "number") {
        if (field.nullable && String(raw).trim() === "") value = null;
        else {
          value = Number(raw);
          if (String(raw).trim() === "" || !Number.isFinite(value) || (field.number_type === "integer" && !Number.isInteger(value))) {
            if (forReview) value = raw;
            else throw new Error(field.path + " 必须填写" + (field.number_type === "integer" ? "整数" : "数字"));
          }
        }
      } else if (field.kind === "list" || field.kind === "object") {
        if (field.nullable && raw == null) value = null;
        else {
          try { value = JSON.parse(raw); } catch (_) { if (forReview) value = raw; else throw new Error(field.path + " 必须填写合法 JSON"); }
          if (!forReview && field.kind === "list" && !Array.isArray(value)) throw new Error(field.path + " 必须是 JSON 列表");
          if (!forReview && field.kind === "object" && (value === null || Array.isArray(value) || typeof value !== "object")) throw new Error(field.path + " 必须是 JSON 对象");
        }
      }
      if (stageSwitch || field.virtual || JSON.stringify(value) !== JSON.stringify(field.value)) patches.push({path:field.path, value:value});
    }
    return patches;
  }
  function isQuickStartInput(path) {
    return /^(?:noise(?:\.|$)|seed$|data\.(?:name|root|path|noise_path|labels_path|annotation_root|seed)$)/.test(path);
  }
  function commandForSavedConfig(command, plan, path) {
    const original = plan.recipe_id ? "--recipe " + plan.recipe_id : "--config " + plan.generated_config_path;
    if (!command || !command.includes(original)) throw new Error("运行计划的配置来源已变化，请重新生成计划");
    return command.replace(original, '--config "' + path + '"');
  }
  function commandForRun(command, plan, saved) {
    // Replace any plan output directory so preview and training share one location.
    return commandForSavedConfig(command, plan, saved.path)
      .replace(/\s+--output-dir(?:=|\s+)(?:"[^"]*"|'[^']*'|\S+)/g, "")
      + ' --output-dir "' + saved.output_dir + '"';
  }
  function currentRunSummary(plan, patches) {
    const fields = state.planSchema?.fields || [];
    const field = function (path) { return fields.find(function (item) { return item.path === path; }); };
    const maxSteps = field("trainer.max_steps");
    const epochs = field("trainer.epochs");
    const budget = maxSteps && Number(parameterValue(maxSteps)) > 0
      ? "总更新步数：" + parameterValue(maxSteps)
      : epochs ? "训练轮数：" + parameterValue(epochs) : "";
    return ["论文方法：" + plan.method, "数据集：" + state.dataset.alias, budget,
      patches.length ? "已修改 " + patches.length + " 个参数，将另存为本次自定义配置。" : ""
    ].filter(Boolean).join("\n");
  }
  async function reviewPlan() {
    const plan = state.plan;
    if (!plan || plan.status !== "ready" || !state.planSchema || state.parameterError) return;
    const signature = reviewSignature();
    if (state.review?.signature === signature && state.review.phase !== "error"
        && state.review.phase !== "started" && Date.now() < state.review.expiresAt) {
      render();
      return;
    }
    const token = ++reviewToken;
    const current = function () { return token === reviewToken && signature === reviewSignature(); };
    state.review = {phase:"saving", signature, lines:[], expiresAt:Date.now() + 9 * 60 * 1000};
    render();
    async function jsonRequest(url, body) {
      const response = await fetch(url, body ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)} : undefined);
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "检查请求失败");
      return result;
    }
    async function cli(command, phase) {
      if (!current()) return false;
      state.review.phase = phase; state.review.lines = []; updateReview();
      let job = await jsonRequest("/api/run", {command});
      while (current()) {
        state.review.lines = job.lines || [];
        if (state.review.lines.includes("Quick Start phase: rehearsing")) state.review.phase = "rehearsing";
        updateReview();
        if (!job.running && job.output_complete) {
          if (job.returncode !== 0) throw new Error((job.lines || []).join("\n") || job.error || "CLI 检查失败");
          return true;
        }
        await new Promise(function (resolve) { window.setTimeout(resolve, 350); });
        if (!current()) return false;
        job = await jsonRequest("/api/jobs/" + encodeURIComponent(job.id));
      }
      return false;
    }
    try {
      const patches = parameterPatches(true);
      const selected = state.methods.find(function (item) { return item.paper_id === plan.paper_id; });
      const source = plan.recipe_id ? {recipe:plan.recipe_id} : {source_path:plan.generated_config_path, recipe_hint:selected?.recipe_id || ""};
      const saved = await jsonRequest("/api/quick-start/review-config", {...source, patches,
        dataset_alias:state.dataset.alias, repartition_validation:state.parameterDraft._repartitionValidation === true});
      if (!current()) return;
      state.review.locations = "本次训练保存位置（开始训练时创建）\n运行目录：" + saved.output_dir + "\n配置文件：" + saved.config_path + "\n训练日志、指标与模型权重保存在同一运行目录。";
      updateReview();
      if (!await cli(commandForRun(plan.dry_run_command, plan, saved) + " --review", "validating")) return;
      state.review.phase = "ready";
      state.review.snapshot = {...source, content:saved.content, dataset_alias:state.dataset.alias, run_id:saved.run_id};
      state.review.details = saved.review_details;
      state.review.summary = [currentRunSummary(plan, patches), draftReviewSummary(saved.review_details)].filter(Boolean).join("\n");
    } catch (error) {
      if (!current()) return;
      state.review.phase = "error";
      state.review.error = String(error.message || error);
    }
    if (current()) updateReview();
  }
  async function executePlan() {
    const review = state.review;
    if (review?.phase !== "ready" || review.signature !== reviewSignature()) return;
    if (Date.now() >= review.expiresAt) return reviewPlan();
    const acknowledge = review.details?.requires_paper_ack === true;
    if (acknowledge && !window.confirm("此配置偏离论文参考参数。确认接受 Review 中列出的变化并启动训练？")) return;
    review.phase = "saving"; updateReview();
    try {
      const response = await fetch("/api/quick-start/training-config", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({...review.snapshot, acknowledge_paper_impact:acknowledge})});
      const saved = await response.json();
      if (!response.ok) throw new Error(saved.error || "保存训练配置失败");
      if (state.review !== review || review.signature !== reviewSignature()) return;
      review.command = commandForRun(state.plan.command, state.plan, saved);
      review.locations = "本次训练保存位置\n运行目录：" + saved.output_dir + "\n配置文件：" + saved.config_path + "\n训练日志、指标与模型权重保存在同一运行目录。";
      review.phase = "started";
      context.setRequest({command:review.command}, review.command);
      render();
      if (window.trainingOutput) window.trainingOutput.render({training:{state:"starting", metrics:[]}});
      context.execute();
    } catch (error) {
      review.phase = "error"; review.error = String(error.message || error); updateReview();
    }
  }
  function updateNoise(event) {
    const native = ["native", "noisy"].includes(state.noise?.dataset_state);
    const addNoise = !native && state.noise?.dataset_state === "clean" && Boolean(document.getElementById("qs-add-noise")?.checked);
    const key = native ? "native" : addNoise ? (document.getElementById("qs-noise")?.value || "") : "clean";
    const selected = (state.noise?.options || []).find(function (item) { return item.key === key; });
    const sameType = key === state.noiseSelection.key;
    const rawRate = sameType ? document.getElementById("qs-rate")?.value : undefined;
    const rateRaw = rawRate ?? (sameType ? state.noiseSelection.rate : null) ?? 0.2;
    const rate = addNoise && selected?.requires_rate ? (String(rateRaw).trim() === "" ? null : Number(rateRaw)) : null;
    const binary = addNoise && key === "binary_asymmetric_rcn";
    const positiveInput = document.getElementById("qs-rho-positive");
    const negativeInput = document.getElementById("qs-rho-negative");
    const positiveRaw = positiveInput?.value ?? state.noiseSelection.rho_positive ?? 0.2;
    const negativeRaw = negativeInput?.value ?? state.noiseSelection.rho_negative ?? 0.1;
    const positive = binary ? (String(positiveRaw).trim() === "" ? null : Number(positiveRaw)) : null;
    const negative = binary ? (String(negativeRaw).trim() === "" ? null : Number(negativeRaw)) : null;
    state.error = "";
    let matrix = null;
    if (key === "class_conditional") {
      try {
        matrix = JSON.parse(document.getElementById("qs-transition-matrix")?.value || JSON.stringify(Array.from({length:state.dataset.num_classes}, function (_, row) { return Array.from({length:state.dataset.num_classes}, function (_, col) { return Number(row === col); }); })));
      } catch (error) { matrix = null; }
    }
    const labelPath = key === "external_torch" ? (document.getElementById("qs-noise-path")?.value ?? state.noiseSelection.path ?? "").trim() : null;
    const rawSeed = document.getElementById("qs-seed")?.value ?? 1;
    const seed = String(rawSeed).trim() === "" ? null : Number(rawSeed);
    const selection = {kind:native ? "native" : addNoise ? "synthetic" : "clean", key:key, rate:rate, seed:seed, rho_positive:positive, rho_negative:negative, transition_matrix:matrix, path:labelPath};
    if (JSON.stringify(selection) === JSON.stringify(state.noiseSelection)) return;
    state.noiseSelection = selection;
    invalidateMethodView();
    render();
  }

  function invalidateMethodView() {
    state.methods = [];
    state.methodCheckSignature = "";
    state.selectedPaperId = "";
    state.methodListExpanded = false;
    state.methodInputs = {};
    state.plan = null;
    state.planSchema = null;
    state.parameterDraft = {};
    state.segmentedPaths = {};
    state.scheduleStash = {};
    state.review = null;
    ++reviewToken;
    ++methodsToken;
    ++planToken;
  }

  function validateNoiseSelectionForCheck() {
    const selection = state.noiseSelection || {};
    const mismatch = noiseDatasetMismatch();
    if (mismatch) { state.error = mismatch; render(); return false; }
    if (!Number.isSafeInteger(selection.seed) || selection.seed < 0) { state.error = "随机种子须填写非负整数"; render(); return false; }
    if (selection.kind === "synthetic") {
      const option = (state.noise?.options || []).find(function (item) { return item.key === selection.key; });
      if (!option) { state.error = "请选择噪声类型"; render(); return false; }
      if (option.requires_rate && (!Number.isFinite(selection.rate) || selection.rate < 0 || selection.rate > 1)) {
        state.error = "人工噪声率须填写 0 到 1 之间的数字"; render(); return false;
      }
      if (selection.key === "binary_asymmetric_rcn" && (!Number.isFinite(selection.rho_positive) || !Number.isFinite(selection.rho_negative) || selection.rho_positive < 0 || selection.rho_negative < 0 || selection.rho_positive + selection.rho_negative >= 1)) {
        state.error = "正类和负类翻转率都必须非负，且两者之和小于 1"; render(); return false;
      }
      if (selection.key === "class_conditional") {
        const matrix = selection.transition_matrix;
        if (!Array.isArray(matrix) || matrix.length !== state.dataset.num_classes || matrix.some(function (row) { return !Array.isArray(row) || row.length !== matrix.length || row.some(function (value) { return typeof value !== "number" || !Number.isFinite(value) || value < 0; }) || Math.abs(row.reduce(function (sum, value) { return sum + value; }, 0) - 1) > 1e-8; })) {
          state.error = "转移矩阵须与类别数一致，各项非负且每行之和为 1"; render(); return false;
        }
      }
      if (selection.key === "external_torch" && !String(selection.path || "").trim()) {
        state.error = "请提供外部标签文件路径"; render(); return false;
      }
    }
    state.error = "";
    return true;
  }
  function saveNativeRate() {
    const value = Number(document.getElementById("qs-native-rate-value")?.value);
    const source = document.getElementById("qs-native-rate-source")?.value.trim() || "";
    if (!Number.isFinite(value) || value < 0 || value > 1 || document.getElementById("qs-native-rate-value")?.value === "" || !source) {
      state.error = "请填写 0 到 1 之间的原始噪声率，并说明数字的依据"; render(); return;
    }
    const rate = {status:state.nativeRateMode, value:value, provenance:source};
    const alias = state.dataset.alias;
    post("/api/datasets/" + encodeURIComponent(alias) + "/declarations", {declarations:{noise_rate:rate}}, "正在保存数据集噪声率…")
      .then(function () { state.error = ""; return datasetFactsChanged(alias); })
      .catch(function (error) { state.error = String(error.message || error); render(); });
  }
  async function advanceQuickStart() {
    if (state.loading) return;
    const steps = quickStartSteps();
    const active = steps[state.currentStep];
    if (!quickStartCanAdvance(active)) return;
    if (active.id === "dataset" && !state.dataset) {
      await probeAndRegister();
      return;
    }
    if (active.id === "noise") {
      if (!validateNoiseSelectionForCheck()) return;
      if (!await loadMethods()) return;
      if (quickStartSteps()[state.currentStep]?.id !== "noise") return;
      if (state.pendingPaper) { await continuePendingPaper(true); return; }
      const methodIndex = quickStartStepIndex("methods");
      if (methodIndex < 0) { state.error = "没有可检查的论文方法。"; render(); return; }
      state.currentStep = methodIndex;
      render();
      return;
    }
    state.currentStep = Math.min(steps.length - 1, state.currentStep + 1);
    if (steps[state.currentStep].id === "review") reviewPlan();
    else render();
  }
  function probeAndRegister() {
    state.path = document.getElementById("qs-path")?.value || state.path;
    if (!state.path) { state.error = "请先选择数据集路径"; render(); return; }
    state.error = "";
    return post("/api/quick-start/probe", {path:state.path}, "正在识别数据集格式…").then(function (payload) { state.probe = payload; render(); if (payload.status === "detected" || payload.status === "already_registered") return registerPath(state.path, null, payload.status === "already_registered"); }).catch(function (error) { state.error = String(error.message || error); render(); });
  }
  function registerPath(path, adapter, alreadyRegistered, discardConfirmed = false) {
    if (!discardConfirmed && state.dataset && !confirmConfigurationChange()) return Promise.resolve(null);
    const message = "正在读取数据集…";
    const register = function () { return post("/api/quick-start/register", {path:path, adapter:adapter || ""}, message); };
    const result = alreadyRegistered && registeredDatasets.has(path)
      ? Promise.resolve(registeredDatasets.get(path)) : register();
    return result.then(async function (payload) {
      if (payload.kind !== "dataset") { state.probe = payload; render(); return; }
      registeredDatasets.set(payload.dataset.path, payload);
      state.dataset = payload.dataset;
      state.path = payload.dataset.path;
      state.error = "";
      invalidateMethodView();
      if (!alreadyRegistered) {
        reads.delete("/api/datasets");
        await loadRegistered();
      }
      await loadNoise();
      if (state.noise) state.currentStep = quickStartStepIndex("noise");
      render();
    }).catch(function (error) { state.error = String(error.message || error); render(); return null; });
  }
  function noiseOptionsUrl(alias) {
    return "/api/quick-start/noises?dataset=" + encodeURIComponent(alias);
  }
  function datasetFactsChanged(alias) {
    reads.delete(noiseOptionsUrl(alias));
    datasetRevisions.set(alias, (datasetRevisions.get(alias) || 0) + 1);
    if (state.dataset?.alias !== alias) return Promise.resolve();
    invalidateMethodView();
    state.noise = null;
    state.currentStep = 0;
    if (context?.isActive?.() === false) return Promise.resolve();
    return openNoiseStep(alias);
  }
  function openNoiseStep(alias) {
    return loadNoise().then(function () {
      if (state.dataset?.alias === alias) state.currentStep = quickStartStepIndex("noise");
      render();
    });
  }
  function datasetNoiseDefault(payload) {
    const key = ["native", "noisy"].includes(payload.dataset_state) ? "native" : "clean";
    return {kind:key, key:key, rate:null, seed:state.noiseSelection.seed};
  }
  function noiseDatasetMismatch() {
    if (!state.noise) return "";
    const kind = state.noiseSelection.kind;
    const native = ["native", "noisy"].includes(state.noise.dataset_state);
    if (native && kind !== "native") return "当前数据集已含噪声，先前的标签设置不适用。";
    if (!native && kind === "native") return "先前选择了使用原始噪声，当前数据集不支持该设置。";
    if (kind === "synthetic" && state.noise.dataset_state !== "clean") return "当前数据集不能添加人工噪声。";
    return "";
  }
  function loadNoise() {
    const alias = state.dataset.alias;
    return readOnce(noiseOptionsUrl(alias), "正在读取标签与噪声选项…").then(function (payload) {
      if (state.dataset?.alias !== alias || state.noise === payload) return payload;
      state.noise = payload;
      state.nativeRateMode = "unknown";
      state.labelsConfirmed = !payload.requires_confirmation;
      if (!noiseInitialized) {
        state.noiseSelection = datasetNoiseDefault(payload);
        noiseInitialized = true;
      }
      render();
      return payload;
    });
  }
  function methodSignature() {
    const alias = state.dataset?.alias;
    const noise = state.noiseSelection;
    return JSON.stringify([alias, noise.kind, noise.key, noise.rate, noise.seed,
      noise.rho_positive, noise.rho_negative, noise.transition_matrix, noise.path,
      datasetRevisions.get(alias) || 0]);
  }
  function loadMethods() {
    if (!state.dataset || !state.noiseSelection) return Promise.resolve(false);
    const signature = methodSignature();
    if (state.methodCheckSignature === signature && state.methods.length) return Promise.resolve(true);
    const token = ++methodsToken;
    const current = function () { return token === methodsToken && signature === methodSignature(); };
    const body = {dataset:state.dataset.alias, noise:state.noiseSelection};
    return reuse(methods, signature, function () {
      return post("/api/quick-start/methods", body, "正在检查论文与当前数据/噪声是否相容…");
    }).then(function (payload) { if (!current()) return false; state.methods = payload.methods || []; state.methodCheckSignature = signature; render(); return true; }).catch(function (error) { if (current()) { state.error = String(error.message || error); render(); } return false; });
  }
  function planRequestSignature() {
    return JSON.stringify([methodSignature(), state.selectedPaperId, state.methodInputs]);
  }
  function buildPlan(options) {
    if (!state.dataset || !state.selectedPaperId) return;
    const token = ++planToken;
    const signature = planRequestSignature();
    const current = function () { return token === planToken && signature === planRequestSignature(); };
    const navigate = options?.navigate !== false;
    const userInputs = {};
    Object.keys(state.methodInputs).forEach(function (key) { const raw = state.methodInputs[key]; if (raw === "") return; try { userInputs[key] = JSON.parse(raw); } catch (_error) { userInputs[key] = raw; } });
    state.plan = null;
    state.planSchema = null;
    state.review = null;
    const body = {dataset:state.dataset.alias, paper_id:state.selectedPaperId, noise:state.noiseSelection, user_inputs:userInputs};
    const origin = state.currentStep;
    return reuse(plans, signature, function () {
      return post("/api/quick-start/plan", body, "正在读取所选论文的 YAML…");
    }).then(function (payload) {
      if (!current()) return;
      state.plan = payload;
      state.parameterError = "";
      const index = quickStartStepIndex("plan");
      if (navigate && index >= 0 && state.currentStep === origin) state.currentStep = index;
      render();
      return loadPlanSchema(payload);
    }).catch(function (error) { if (!current()) return; state.error = String(error.message || error); render(); });
  }
  async function continuePendingPaper(methodsChecked = false) {
    const pending = state.pendingPaper;
    if (!pending || !state.dataset || !state.noise) return;
    if (state.noise.requires_confirmation && !state.labelsConfirmed) return;
    if (!validateNoiseSelectionForCheck()) return;
    if (!methodsChecked && !await loadMethods()) return;
    const selected = state.methods.find(function (item) { return item.paper_id === pending.paperId; });
    if (!selected || !["ready", "needs_input"].includes(selected.status)) {
      state.error = selected ? "所选论文与当前数据集或噪声设置不相容。" : "未找到所选论文的适用性结果。";
      state.currentStep = quickStartStepIndex("methods");
      state.pendingPaper = null;
      render();
      return;
    }
    state.pendingPaper = null;
    state.selectedPaperId = pending.paperId;
    state.methodInputs = {};
    state.plan = null;
    state.planSchema = null;
    state.parameterDraft = {};
    state.segmentedPaths = {};
    state.scheduleStash = {};
    state.methodListExpanded = false;
    await buildPlan();
  }

  async function openPaper(paperId, recipeId, adapter) {
    if (!confirmConfigurationChange()) return;
    state.error = "";
    state.pendingPaper = null;
    context?.switchModule?.("quickstart");
    try {
      if (!registeredLoaded) await loadRegistered();
      const requiredAdapter = typeof adapter === "string" ? adapter : String(adapter?.name || adapter?.dataset || "");
      const registered = state.registered.find(function (item) { return item.adapter === requiredAdapter; });
      if (!state.dataset) {
        if (!registered) {
          state.currentStep = 0;
          state.error = "请先登记论文配置对应的数据集（" + (requiredAdapter || "未识别的数据集") + "），再开始训练。";
          render();
          return;
        }
        await registerPath(registered.location, null, true, true);
      }
      if (!state.dataset || !state.noise) {
        state.currentStep = 0;
        render();
        return;
      }
      state.pendingPaper = {paperId:paperId, recipeId:recipeId};
      state.currentStep = quickStartStepIndex("noise");
      render();
    } catch (error) {
      state.error = String(error.message || error);
      render();
    }
  }
  function mount(target, options) {
    panel = target;
    context = options || {};
    renderedStep = null;
    if (!registeredLoaded && !state.registered.length) loadRegistered().then(render);
    if (state.dataset && !state.noise) openNoiseStep(state.dataset.alias).catch(function (error) {
      state.error = String(error.message || error);
      render();
    });
    render();
  }
  function refreshNoiseFacts() {
    return state.dataset ? datasetFactsChanged(state.dataset.alias) : Promise.resolve();
  }
  window.quickStartController = {mount:mount, render:render, onModuleEnter:mount, openPaper:openPaper,
    datasetFactsChanged:datasetFactsChanged,
    showCompatibilityGuide:function () { render(); return state.noise ? Promise.resolve() : loadNoise(); }};
}());
