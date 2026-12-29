const paths={
 compress:'M9 3v6H3m12-6v6h6M3 15h6v6m6 0v-6h6M3 3l6 6m6 6 6 6M3 21l6-6m6-6 6-6',
 folder:'M3 19V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v1M3 19l3-8h16l-3 9H4Z',
 flask:'M9 3h6m-5 0v6L3 19q-1 2 2 2h14q3 0 2-2L14 9V3M7 14h10',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2l-2 2v1m0 3v.1',
 moon:'M20.5 14a9 9 0 0 1-10.6-11A9.2 9.2 0 1 0 20.5 14Z',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19m0-14-1.5 1.5m-11 11L5 19',
 upload:'M12 16V3m-5 5 5-5 5 5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4',
 download:'M12 3v12m-5-5 5 5 5-5M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4',
 drag:'M9 7l-5 5 5 5m6-10 5 5-5 5',
 image:'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Zm-2 14 5-5 4 4 4-5 5 6M16 7.8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0',
 minus:'M5 12h14',plus:'M5 12h14M12 5v14',expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
 close:'M6 6l12 12M6 18 18 6',
 settings:'M3 6h3m4 0h11M3 12h11m4 0h3M3 18h5m4 0h9M10 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0m8 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0m-6 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
 reset:'M3 5v6h6M3 11a9 9 0 1 1 2 7',down:'M6 9l6 6 6-6',arrow:'M4 12h16m-6-6 6 6-6 6',
 lock:'M7 10V7a5 5 0 0 1 10 0v3M6 10h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2Zm6 4v3',
 drop:'M9 3H5q-2 0-2 2v4m12-6h4q2 0 2 2v4M3 15v4q0 2 2 2h4m3-9 10 3-5 2-2 5Z'
};
export function icon(el,name){el.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>'}
document.querySelectorAll('i[data-icon]').forEach(i=>icon(i,i.dataset.icon));
