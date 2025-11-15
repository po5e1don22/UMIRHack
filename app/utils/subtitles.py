from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SubtitleLine:
    index: int
    start: float
    end: float
    text: str


def allocate_timings(lines: List[str], total_duration: float, line_durations: Optional[List[float]] = None) -> List[SubtitleLine]:
    """
    Распределяем длительность между строками.
    Если line_durations предоставлен, использует реальные длительности каждой строки.
    Иначе пропорционально распределяет длительность.
    Минимальное время на строку — 0.9с.
    
    line_durations формат: [line1_dur, pause1, line2_dur, pause2, line3_dur, pause3, ...]
    Для N строк будет 2*N-1 элементов (последняя пауза отсутствует).
    """
    if line_durations and len(line_durations) > 0:
        # Use real line durations for accurate synchronization
        times: List[SubtitleLine] = []
        t = 0.0
        
        for i, line in enumerate(lines):
            # line_durations format: [line1_dur, pause1, line2_dur, pause2, ...]
            # For line i, duration is at index i*2, pause is at i*2+1 (if exists)
            line_dur_idx = i * 2
            
            if line_dur_idx < len(line_durations):
                line_dur = line_durations[line_dur_idx]
            else:
                # Fallback: estimate from remaining time
                remaining_lines = len(lines) - i
                line_dur = max(0.9, (total_duration - t) / remaining_lines) if remaining_lines > 0 else 0.9
            
            start = t
            end = min(total_duration, start + line_dur)
            times.append(SubtitleLine(index=i+1, start=start, end=end, text=line))
            t = end
            
            # Add pause duration if exists (pause is at i*2+1, but only if not last line)
            if i < len(lines) - 1:
                pause_idx = line_dur_idx + 1
                if pause_idx < len(line_durations):
                    t += line_durations[pause_idx]
        
        # Ensure last subtitle ends at total_duration
        if times:
            times[-1].end = total_duration
        
        return times
    
    # Fallback: proportional distribution
    n = max(1, len(lines))
    base = total_duration / n
    base = max(0.9, base)

    times: List[SubtitleLine] = []
    t = 0.0
    for i, line in enumerate(lines, start=1):
        start = t
        end = min(total_duration, start + base)
        times.append(SubtitleLine(index=i, start=start, end=end, text=line))
        t = end
    # если из-за округления остался хвост, расширим последнюю строку
    if times:
        times[-1].end = total_duration
    return times


def _fmt_tc(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(lines: List[SubtitleLine]) -> str:
    blocks = []
    for line in lines:
        blocks.append(
            f"{line.index}\n{_fmt_tc(line.start)} --> {_fmt_tc(line.end)}\n{line.text}\n"
        )
    return "\n".join(blocks)


