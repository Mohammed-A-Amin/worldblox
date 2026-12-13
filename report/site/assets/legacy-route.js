const aliases = {
  data: 'pipeline', 'pipeline-title': 'pipeline', 'jev-title': 'jev', 'south-title': 'south-hall', 'seoul-title': 'photo-wall',
  'berkeley-heading': 'berkeley', 'seoul-heading': 'seoul', 'sf-heading': 'san-francisco',
  'roof-benchmark': 'benchmark', 'roof-title': 'benchmark', 'iteration-title': 'iterations',
  'project-record': 'timeline', 'record-title': 'timeline', 'next-title': 'next-test'
};
const target = location.hash.slice(1);
const destination = document.querySelector('a').hash;
location.replace('/' + (target ? '#' + (aliases[target] || target) : destination));
