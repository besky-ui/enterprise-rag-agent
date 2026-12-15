import type { ReactNode } from 'react';
export type IconName = 'logo'|'overview'|'chat'|'tasks'|'shield'|'chart'|'arrow'|'refresh'|'lock'|'logout'|'book'|'clock'|'check'|'plus';
const paths: Record<IconName, ReactNode> = {
logo:<><path d="m12 2 9 5v10l-9 5-9-5V7z"/><path d="m3 7 9 5 9-5M12 12v10M7.5 4.5l9 5v5"/></>,
overview:<><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
chat:<path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5H4l2.1-4.2A8.5 8.5 0 1 1 21 11.5Z"/>,
tasks:<><rect x="5" y="3" width="14" height="18" rx="2"/><path d="m8 9 1.5 1.5L12 8m1 2h3M8 15h8"/></>,
shield:<><path d="m12 2 8 4v6c0 5-4 8-8 10-4-2-8-5-8-10V6z"/><path d="m8.5 12 2.5 2.5 4.5-5"/></>,
chart:<><path d="M3 3v18h18M7 16v-4m5 4V7m5 9v-6"/></>,
arrow:<path d="m4 12 15 0m-6-6 6 6-6 6"/>,refresh:<><path d="M20 8a8 8 0 0 0-14-3L3 8m0-5v5h5M4 16a8 8 0 0 0 14 3l3-3m0 5v-5h-5"/></>,lock:<><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 1 1 8 0v4"/></>,logout:<><path d="M10 17v4H4V3h6v4m-1 5h12m-4-4 4 4-4 4"/></>,book:<><path d="M3 4h7a2 2 0 0 1 2 2v15a3 3 0 0 0-3-2H3zm18 0h-7a2 2 0 0 0-2 2v15a3 3 0 0 1 3-2h6z"/></>,clock:<><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,check:<path d="m5 12 4 4 10-10"/>,plus:<path d="M12 5v14M5 12h14"/>};
export function Icon({name,size=20}:{name:IconName;size?:number}){return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>}
