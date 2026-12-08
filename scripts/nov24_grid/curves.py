"""Render the measured G1 trajectories without a plotting dependency on the Mac."""
from math import ceil, floor

SERIES = [('G1-25', '#0072b2'), ('G1-50', '#d55e00'), ('G1-100', '#237555')]


def render(rows):
    panels = [('REST2', '72 人 REST2'), ('REST1', '72 人 REST1'), ('overall217', '217 人总体')]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 330">',
             '<title>G1 各训练规模逐轮验证解释率</title><rect width="960" height="330" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#222">']
    for panel, (key, title) in enumerate(panels):
        left = 54 + 313 * panel
        values = [r[key] for r in rows]
        low = floor(min(values)/5)*5
        high = max(low+5, ceil(max(values)/5)*5)
        def xy(epoch, value):
            return left + (epoch-1)*245/19, 241 - (value-low)*176/(high-low)
        parts.append(f'<text x="{left}" y="33" font-size="19">{title} (%)</text>')
        for tick in (low, (low+high)/2, high):
            _, y = xy(1,tick)
            parts.extend([f'<path d="M{left},{y}h245" stroke="#ddd"/>',
                          f'<text x="{left-5}" y="{y+4}" text-anchor="end">{tick:g}</text>'])
        for epoch in (1,5,10,15,20):
            x, _ = xy(epoch,low)
            parts.append(f'<text x="{x}" y="262" text-anchor="middle">{epoch}</text>')
        for arm,color in SERIES:
            pts = [xy(r['epoch'], r[key]) for r in rows if r['arm']==arm]
            if pts:
                points = ' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
    for i,(arm,color) in enumerate(SERIES):
        if any(r['arm']==arm for r in rows):
            x = 260 + 140*i
            parts.append(f'<text x="{x}" y="308" fill="{color}">{arm[3:]}% 训练人群</text>')
    parts.append('<text x="860" y="293">轮次</text></g></svg>')
    return '\n'.join(parts)
