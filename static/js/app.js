const API_BASE = '/api/v1';

function showPage(pageName) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById('page-' + pageName).classList.add('active');
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.querySelector('[data-page="' + pageName + '"]').classList.add('active');

  if (pageName === 'videos') loadVideos();
  else if (pageName === 'workbench') loadWorkbench();
  else if (pageName === 'clips') loadClips();
}

document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => showPage(btn.dataset.page));
});

function showToast(msg, type) {
  type = type || 'success';
  const toast = document.createElement('div');
  toast.className = 'toast toast-' + type;
  toast.textContent = msg;
  document.body.appendChild(toast);
  setTimeout(function() { toast.remove(); }, 3000);
}

function formatTime(seconds) {
  var h = Math.floor(seconds / 3600);
  var m = Math.floor((seconds % 3600) / 60);
  var s = Math.floor(seconds % 60);
  if (h > 0) return h + ':' + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
  return m + ':' + String(s).padStart(2, '0');
}

function formatSize(bytes) {
  if (bytes > 1073741824) return (bytes / 1073741824).toFixed(1) + ' GB';
  if (bytes > 1048576) return (bytes / 1048576).toFixed(1) + ' MB';
  return (bytes / 1024).toFixed(1) + ' KB';
}

function statusBadge(status) {
  var map = { ready: 'status-ready', processing: 'status-processing', error: 'status-error', uploading: 'status-uploading' };
  var labels = { ready: '已完成', processing: '处理中', error: '失败', uploading: '上传中' };
  return '<span class="status-badge ' + (map[status] || '') + '">' + (labels[status] || status) + '</span>';
}

