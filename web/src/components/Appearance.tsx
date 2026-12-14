import React, {useLayoutEffect, useState} from 'react';
import {Check, Monitor, Moon, Palette, Sun} from 'lucide-react';
import {bridge} from '../bridge';
import type {ThemeMode} from '../types';
import {appearanceKey, palettes, readAppearance, type Accent} from '../appearance';

const modes = [['system','跟随系统',Monitor],['light','浅色',Sun],['dark','深色',Moon]] as const;

export function useAppearance() {
  const [choice,setChoice] = useState<{mode:ThemeMode;accent:Accent}>(readAppearance);
  const [temporary,setTemporary] = useState(false);
  const {mode,accent} = choice;
  useLayoutEffect(()=>{
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const root = document.documentElement;
    const apply = ()=>{
      const theme = mode === 'system' ? bridge.caps.hostTheme ?? (mq.matches?'dark':'light') : mode;
      root.dataset.theme = theme;
      root.dataset.mode = mode;
      root.style.colorScheme = theme;
      root.style.setProperty('--accent',palettes[accent][theme]);
    };
    apply();
    mq.addEventListener('change',apply);
    const unsubscribe = bridge.onHostTheme(apply);
    return ()=>{mq.removeEventListener('change',apply); unsubscribe()};
  },[mode,accent]);

  function select(next:typeof choice) {
    setChoice(next);
    try { localStorage.setItem(appearanceKey,JSON.stringify(next)); setTemporary(false) }
    catch { setTemporary(true) }
  }

  return {mode,accent,select,temporary};
}

export function Appearance({mode,accent,select,temporary}: ReturnType<typeof useAppearance>) {
  return <>
    <button className="fh-icon" title="外观设置" aria-label="外观设置" popoverTarget="appearance">
      <Palette size={17} color="var(--accent)"/>
    </button>
    <div popover="auto" id="appearance" role="dialog" aria-label="外观">
      <strong>外观</strong>
      <div role="group" aria-label="明暗模式">
        {modes.map(([key,label,Icon])=><button key={key} aria-pressed={mode===key}
          onClick={()=>select({accent,mode:key})}><Icon size={15}/>{label}</button>)}
      </div>
      <strong>强调色</strong>
      <div role="group" aria-label="强调色">
        {(Object.keys(palettes) as Accent[]).map(key=>{
          const color=palettes[key];
          return <button key={key} aria-pressed={accent===key} onClick={()=>select({mode,accent:key})}>
            <span style={{'--light':color.light,'--dark':color.dark} as React.CSSProperties}>
              {accent===key&&<Check size={13} strokeWidth={3}/>}
            </span>{color.name}
          </button>;
        })}
      </div>
      {temporary&&<small role="status">浏览器限制了存储，本次选择仅在当前页面生效。</small>}
    </div>
  </>;
}
