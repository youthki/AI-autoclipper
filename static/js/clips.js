async function loadClips() {
  var page = document.getElementById('page-clips');
  page.innerHTML = ''
    + '<div class="card" style="padding:20px 24px;">'
      + '<div style="display:flex;justify-content:space-between;align-items:center;">'
        + '<h3 style="font-size:16px;font-weight:600;">🎬 切片库</h3>'
        + '<select id="clip-video-filter" onchange="loadClipList()" style="padding:7px 14px;border-radius:8px;border:1px solid #ddd;font-size:13px;background:#fff;">'
          + '<option value="">全部视频</option>'
        + '</select>'
      + '</div>'
    + '</div>'
    + '<div id="clip-grid" class="clip-grid"><div class="loading">加载中...</div></div>';

  try {
    var res = await fetch(API_BASE + '/videos?status=ready&page_size=100');
    var data = await res.json();
    var select = document.getElementById('clip-video-filter');
    data.items.forEach(function(v) {
      var opt = document.createElement('option');
      opt.value = v.id;
      opt.textContent = v.title || v.original_filename;
      select.appendChild(opt);
    });
  } catch (e) {}

  loadClipList();
}

var HIGHLIGHT_LABELS = {
  'ai_decision': 'AI 生成',
  'keyword_match': '关键词',
  'visual_change': '视觉检测',
  'danmaku_peak': '弹幕高峰',
  'manual': '手动'
};

var TAG_CLASS = {
  'ai_decision': 'tag-ai',
  'keyword_match': 'tag-keyword',
  'visual_change': 'tag-visual',
  'danmaku_peak': 'tag-danmaku',
  'manual': 'tag-manual'
};

function buildClipCard(c) {
  var tagLabel = HIGHLIGHT_LABELS[c.highlight_type] || c.highlight_type;
  var tagCls = TAG_CLASS[c.highlight_type] || 'tag-manual';

  // 缩略图
  var thumb;
  if (c.thumbnail_path) {
    thumb = '<img src="' + API_BASE + '/clips/' + c.id + '/thumbnail" alt=""'
      + ' onerror="var p=this.parentElement;p.innerHTML=\'<div class=thumb-fallback>▶</div>\'" />'
      + '<div class="play-overlay"><span>▶</span></div>';
  } else {
    thumb = '<div class="thumb-fallback">▶</div>'
      + '<div class="play-overlay"><span>▶</span></div>';
  }

  // 时长
  var dur = formatDuration(c.duration);

  // 音频按钮
  var audioBtn = c.audio_path
    ? '<button class="clip-act-dl" onclick="playClipAudio(' + c.id + ')" title="播放音频">🎵</button>'
    : '';

  // 日期
  var dateStr = '';
  if (c.created_at) {
    var d = new Date(c.created_at);
    dateStr = d.getFullYear() + '-' + String(d.getMonth()+1).padStart(2,'0') + '-' + String(d.getDate()).padStart(2,'0');
  }

  return ''
    + '<div class="clip-card">'
      + '<div class="clip-thumb" onclick="playClip(' + c.id + ')">'
        + thumb
        + '<div class="clip-duration">' + dur + '</div>'
      + '</div>'
      + '<div class="clip-info">'
        + '<div class="clip-title" title="' + escAttr(c.title || '未命名切片') + '">' + escHtml(c.title || '未命名切片') + '</div>'
        + '<div class="clip-sub">'
          + '<span class="tag ' + tagCls + '">' + tagLabel + '</span>'
          + '<span>⏱ ' + formatTime(c.start_time) + ' - ' + formatTime(c.end_time) + '</span>'
          + (dateStr ? '<span>' + dateStr + '</span>' : '')
        + '</div>'
        + '<div class="clip-actions">'
          + '<button class="clip-act-play" onclick="playClip(' + c.id + ')">▶ 播放</button>'
          + '<button class="clip-act-dl" onclick="downloadClip(' + c.id + ')">⬇ 下载</button>'
          + audioBtn
          + '<button class="clip-act-del" onclick="deleteClip(' + c.id + ')">🗑 删除</button>'
        + '</div>'
      + '</div>'
    + '</div>';
}

async function loadClipList() {
  var grid = document.getElementById('clip-grid');
  if (!grid) return;
  var videoFilter = document.getElementById('clip-video-filter');
  var videoId = videoFilter ? videoFilter.value : '';
  var params = new URLSearchParams({ page: '1', page_size: '50' });
  if (videoId) params.set('video_id', videoId);

  try {
    var res = await fetch(API_BASE + '/clips?' + params);
    var data = await res.json();
    if (!data.items || data.items.length === 0) {
      grid.innerHTML = '<div class="empty" style="grid-column:1/-1;">暂无切片，在 AI 工作台生成吧 ✂️</div>';
      return;
    }
    grid.innerHTML = data.items.map(buildClipCard).join('');
  } catch (e) {
    grid.innerHTML = '<div class="empty" style="grid-column:1/-1;">加载失败: ' + e.message + '</div>';
  }
}

/* ── 辅助 ── */
function escHtml(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function escAttr(s) { return s.replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

function formatDuration(sec) {
  var h = Math.floor(sec / 3600);
  var m = Math.floor((sec % 3600) / 60);
  var s = Math.floor(sec % 60);
  if (h > 0) return h + ':' + pad2(m) + ':' + pad2(s);
  return m + ':' + pad2(s);
}
function pad2(n) { return String(n).padStart(2, '0'); }

/* ── 操作 ── */
function playClip(id) {
  var url = API_BASE + '/clips/' + id + '/stream';
  var w = window.open('', '_blank');
  w.document.write('<!DOCTYPE html><html><head><meta charset=utf-8><title>播放</title><style>body{margin:0;background:#000;display:flex;align-items:center;justify-content:center;min-height:100vh}video{max-width:100vw;max-height:100vh}</style></head><body><video controls autoplay src="' + url + '"></video></body></html>');
}

function playClipAudio(id) {
  var url = API_BASE + '/clips/' + id + '/audio';
  var w = window.open('', '_blank');
  w.document.write('<!DOCTYPE html><html><head><meta charset=utf-8><title>音频</title><style>body{margin:0;background:#111;display:flex;align-items:center;justify-content:center;min-height:100vh;flex-direction:column;}audio{width:400px;max-width:90%}</style></head><body><audio controls autoplay src="' + url + '"></audio><br><a href="' + url + '" download style="color:#4fc3f7;">⬇ 下载音频</a></body></html>');
}

function downloadClip(id) {
  window.open(API_BASE + '/clips/' + id + '/download', '_blank');
}

async function deleteClip(id) {
  if (!confirm('确定删除该切片吗？')) return;
  try {
    await fetch(API_BASE + '/clips/' + id, { method: 'DELETE' });
    showToast('已删除', 'success');
    loadClipList();
  } catch (e) {
    showToast('删除失败', 'error');
  }
}
