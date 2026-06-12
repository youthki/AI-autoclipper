var currentWorkbenchVideoId = null;
var workbenchReady = false;

async function loadWorkbench() {
  var page = document.getElementById('page-workbench');

  // 首次加载才渲染 HTML
  if (!workbenchReady) {
    page.innerHTML = '<div class="card"><h3 style="margin-bottom:12px;">选择视频</h3><select id="wb-video-select" onchange="onVideoSelect(this.value)" style="padding:8px 12px;border-radius:8px;border:1px solid #ddd;width:100%;"><option value="">-- 请选择视频 --</option></select></div><div class="card"><h3 style="margin-bottom:12px;">🔍 搜索片段</h3><div class="search-box"><input class="input" id="search-input" placeholder="输入自然语言搜索，如\'搞笑片段\'..." style="margin-bottom:8px;"><div style="display:flex;gap:16px;align-items:center;margin-bottom:8px;font-size:13px;color:#666;"><label>🎙 文本 <input type="range" id="text-weight" min="0" max="100" value="70" style="width:80px;vertical-align:middle;"><span id="text-w-val">70%</span></label><label>🎬 画面 <input type="range" id="visual-weight" min="0" max="100" value="30" style="width:80px;vertical-align:middle;"><span id="visual-w-val">30%</span></label></div><div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;"><button class="btn btn-primary" onclick="doSearch()">搜索</button><label style="font-size:12px;color:#888;cursor:pointer;display:flex;align-items:center;gap:4px;"><input type="checkbox" id="use-llm-rerank" checked onchange="var c=this.checked;this.parentElement.style.color=c?\'#888\':\'#ccc\'"> 🤖 LLM 重排序</label></div></div><div id="search-results"></div></div><div class="card"><h3 style="margin-bottom:12px;">🔥 AI 高光检测</h3><button class="btn btn-primary" onclick="loadHighlights()">查看高光时刻</button><div id="highlights-container" style="margin-top:12px;"></div></div>';

    // 权重滑块联动
    setTimeout(function() {
      var t = document.getElementById('text-weight');
      var v = document.getElementById('visual-weight');
      if (t && v) {
        t.addEventListener('input', function() { document.getElementById('text-w-val').textContent = t.value + '%'; v.value = 100 - t.value; document.getElementById('visual-w-val').textContent = v.value + '%'; });
        v.addEventListener('input', function() { document.getElementById('visual-w-val').textContent = v.value + '%'; t.value = 100 - v.value; document.getElementById('text-w-val').textContent = t.value + '%'; });
      }
    }, 100);

    try {
      var res = await fetch(API_BASE + '/videos?status=ready&page_size=50');
      var data = await res.json();
      var select = document.getElementById('wb-video-select');
      data.items.forEach(function(v) {
        var opt = document.createElement('option');
        opt.value = v.id;
        opt.textContent = v.title || v.original_filename;
        select.appendChild(opt);
      });
    } catch (e) {
      console.error('Failed to load videos', e);
    }

    workbenchReady = true;
  }
}

function onVideoSelect(videoId) {
  currentWorkbenchVideoId = videoId ? parseInt(videoId) : null;
  var sr = document.getElementById('search-results');
  var hc = document.getElementById('highlights-container');
  if (sr) sr.innerHTML = '';
  if (hc) hc.innerHTML = '';
}

async function doSearch() {
  if (!currentWorkbenchVideoId) { showToast('请先选择视频', 'error'); return; }
  var input = document.getElementById('search-input');
  var query = input ? input.value.trim() : '';
  if (!query) { showToast('请输入搜索内容', 'error'); return; }

  var resDiv = document.getElementById('search-results');
  if (!resDiv) return;
  resDiv.innerHTML = '<div class="loading">搜索中...</div>';

  try {
    var tSlider = document.getElementById('text-weight');
    var vSlider = document.getElementById('visual-weight');
    var llmCheck = document.getElementById('use-llm-rerank');
    var body = {
      query: query,
      top_k: 10,
      audio_weight: tSlider ? parseInt(tSlider.value) / 100 : -1,
      video_weight: vSlider ? parseInt(vSlider.value) / 100 : -1,
      use_llm_rerank: llmCheck ? llmCheck.checked : true,
    };
    if (currentWorkbenchVideoId) body.video_id = currentWorkbenchVideoId;

    var res = await fetch(API_BASE + '/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    var data = await res.json();

    if (!data.results || data.results.length === 0) {
      resDiv.innerHTML = '<div class="empty">未找到匹配片段 😕</div>';
      return;
    }

    resDiv.innerHTML = data.results.map(function(r) {
      var scoreInfo = (r.score * 100).toFixed(0) + '%';
      if (r.text_score != null) scoreInfo += ' 🎙' + (r.text_score * 100).toFixed(0) + '%';
      if (r.visual_score != null) scoreInfo += ' 🎬' + (r.visual_score * 100).toFixed(0) + '%';
      var sourceTag = r.source === 'visual' ? ' 🎬画面' : (r.source === 'both' ? ' 🎙+🎬' : ' 🎙文本');
      return '<div class="highlight-item"><div><span class="hl-time">' + formatTime(r.start_time) + ' - ' + formatTime(r.end_time) + '</span><span class="hl-reason">' + (r.text || '').substring(0, 80) + sourceTag + '</span></div><div style="display:flex;align-items:center;gap:8px;"><span class="hl-score">' + scoreInfo + '</span><button class="btn btn-primary" style="font-size:11px;padding:4px 10px;" onclick="quickClip(' + r.video_id + ', ' + r.start_time + ', ' + r.end_time + ', \'' + query.replace(/'/g, "\\'") + '\')">生成切片</button></div></div>';
    }).join('');
  } catch (e) {
    resDiv.innerHTML = '<div class="empty">搜索失败: ' + e.message + '</div>';
  }
}

async function loadHighlights() {
  if (!currentWorkbenchVideoId) { showToast('请先选择视频', 'error'); return; }
  var container = document.getElementById('highlights-container');
  if (!container) return;
  container.innerHTML = '<div class="loading">加载中...</div>';

  try {
    var res = await fetch(API_BASE + '/highlights/' + currentWorkbenchVideoId);
    var data = await res.json();
    if (!data || data.length === 0) {
      container.innerHTML = '<div class="empty">未检测到高光时刻</div>';
      return;
    }
    container.innerHTML = data.map(function(h) {
      return '<div class="highlight-item"><div><span class="hl-time">' + formatTime(h.start_time) + ' - ' + formatTime(h.end_time) + '</span><span class="hl-reason">' + h.reason + '</span></div><div style="display:flex;align-items:center;gap:8px;"><span class="hl-score">' + (h.confidence * 100).toFixed(0) + '%</span><button class="btn btn-primary" style="font-size:11px;padding:4px 10px;" onclick="quickClip(' + h.video_id + ', ' + h.start_time + ', ' + h.end_time + ', \'' + (h.reason || '高光').replace(/'/g, "\\'") + '\')">生成切片</button></div></div>';
    }).join('');
  } catch (e) {
    container.innerHTML = '<div class="empty">加载失败: ' + e.message + '</div>';
  }
}

async function quickClip(videoId, startTime, endTime, title) {
  try {
    var res = await fetch(API_BASE + '/clips/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video_id: videoId, start_time: startTime, end_time: endTime, title: title }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || 'Failed');
    showToast('切片生成成功！可在切片库查看', 'success');
  } catch (e) {
    showToast('切片生成失败: ' + e.message, 'error');
  }
}
