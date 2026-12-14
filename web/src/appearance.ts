export const palettes = {
  indigo: {name:'靛蓝', light:'#4055B5', dark:'#A7B8FF'},
  graphite: {name:'石墨', light:'#475366', dark:'#C5CFDF'},
  violet: {name:'藤紫', light:'#7446A5', dark:'#DBB6FF'},
  clay: {name:'陶土', light:'#A5452C', dark:'#FFA98C'},
  berry: {name:'莓红', light:'#A63361', dark:'#FFA8C6'},
  pine: {name:'松绿', light:'#126957', dark:'#75D8BD'},
} as const;

export type Accent = keyof typeof palettes;
export const appearanceKey = 'hwlab.studio.appearance.v1';

export function readAppearance() {
  try {
    const value = JSON.parse(localStorage.getItem(appearanceKey) || '{}');
    return {
      mode: ['system','light','dark'].includes(value.mode) ? value.mode : 'system',
      accent: typeof value.accent === 'string' && Object.hasOwn(palettes,value.accent) ? value.accent : 'indigo',
    };
  } catch {
    return {mode:'system',accent:'indigo'};
  }
}
