(function () {
  "use strict";

  let detailMode = false;
  let latestJob = null;

  function text(value) { return value == null ? "-" : String(value); }

  function simpleSummary(training) {
    if (!training) return "";
    const labels = {starting: "正在启动", running: "训练中", completed: "已完成", failed: "训练失败", cancelled: "已取消"};
    const parts = [labels[training.state] || training.state];
    if (training.stage) parts.push("阶段：" + training.stage);
    if (training.fold_number != null) {
      parts.push("fold " + training.fold_number + (training.total_folds ? "/" + training.total_folds : ""));
    }
    if (training.completed_epoch != null) {
      const total = training.total_epochs == null ? "" : "/" + training.total_epochs;
      parts.push((training.budget_scope === "stage" ? "阶段 epoch：" : "最近完成 epoch：") +
        training.completed_epoch + total);
    } else if (training.total_epochs != null) {
      parts.push("总 epoch：" + training.total_epochs);
    }
    if (training.warning) parts.push("状态读取提示：" + training.warning);
    if (training.epoch_seconds != null) parts.push("本轮 " + training.epoch_seconds.toFixed(1) + " s");
    if (training.eta_seconds != null) parts.push("本阶段估计剩余 " + Math.ceil(training.eta_seconds) + " s");
    if (training.displayed_accuracy != null && training.accuracy_split) {
      const splits = {clean_validation: "干净验证", noisy_validation: "带噪验证", validation: "验证", test: "测试"};
      parts.push((splits[training.accuracy_split] || training.accuracy_split) + "准确率 " +
        (training.displayed_accuracy * 100).toFixed(2) + "%");
    }
    return parts.join(" · ");
  }

  function render(job) {
    latestJob = job;
    const panel = document.getElementById("training-output");
    const summary = document.getElementById("training-summary");
    const metrics = document.getElementById("training-metrics");
    if (!panel || !summary || !metrics) return;
    const training = job && job.training;
    const upper = document.getElementById("qs-training-output");
    if (upper) upper.hidden = !training;
    summary.classList.toggle("hidden", Boolean(upper && training));
    panel.classList.toggle("hidden", !training);
    if (!training) {
      const raw = document.getElementById("output");
      if (raw) raw.classList.remove("hidden");
      metrics.classList.add("hidden");
      return;
    }
    summary.textContent = simpleSummary(training);
    if (upper) {
      document.getElementById("qs-training-summary").textContent = simpleSummary(training);
      const bar = document.getElementById("qs-training-progress");
      const label = document.getElementById("qs-training-progress-label");
      const stepBased = Number(training.total_steps) > 0;
      const total = Number(stepBased ? training.total_steps : training.total_epochs);
      const completed = Number(stepBased ? training.completed_step : training.completed_epoch) || 0;
      if (training.state === "completed") {
        bar.value = 100;
        label.textContent = "已完成（100%）";
      } else if (total > 0) {
        const percent = Math.max(0, Math.min(100, completed / total * 100));
        bar.value = percent;
        label.textContent = completed + " / " + total + (stepBased ? " 步" : " 轮") + "（" + Math.floor(percent) + "%）";
      } else {
        if (["failed", "cancelled"].includes(training.state)) bar.value = 0;
        else bar.removeAttribute("value");
        label.textContent = training.state === "starting" ? "正在启动训练…" : "";
      }
    }
    metrics.textContent = (training.metrics || []).map(function (row) {
      return JSON.stringify(row);
    }).join("\n") || "尚无已 flush 的 metrics.jsonl 事件。";
    applyToggle(detailMode);
  }

  function applyToggle(detail) {
    const raw = document.getElementById("output");
    const metrics = document.getElementById("training-metrics");
    if (raw) raw.classList.toggle("hidden", !detail);
    if (metrics) metrics.classList.toggle("hidden", !detail);
    const simple = document.getElementById("training-simple");
    const detailed = document.getElementById("training-detail");
    if (simple) simple.classList.toggle("primary", !detail);
    if (detailed) detailed.classList.toggle("primary", detail);
  }

  function toggle(detail) {
    detailMode = Boolean(detail);
    applyToggle(detailMode);
  }

  window.trainingOutput = {render: render, toggle: toggle, refresh:function () { render(latestJob); }};
}());
