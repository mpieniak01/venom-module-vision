# Windows PowerShell 5.1. Stdout carries only bounded JSON reports and frame bytes.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Capture.Frames.MediaFrameSourceGroup,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.MediaCapture,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.MediaCaptureInitializationSettings,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.Frames.MediaFrameReader,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.Frames.MediaFrameReaderStartStatus,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.Buffer,Windows.Storage.Streams,ContentType=WindowsRuntime]

function Get-VisionTask($name) {
    [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq $name
    } | Select-Object -First 1
}
$operation = Get-VisionTask 'IAsyncOperation`1'
$action = Get-VisionTask 'IAsyncAction'
function Wait-VisionAction($op) {
    $task = $action.Invoke($null, @($op))
    if (!$task.Wait(5000)) { $op.Cancel(); throw 'timeout' }
    $task.GetAwaiter().GetResult() | Out-Null
}
function Get-VisionValue($op, [Type]$type) {
    $task = $operation.MakeGenericMethod($type).Invoke($null, @($op))
    if (!$task.Wait(5000)) { $op.Cancel(); throw 'timeout' }
    $task.GetAwaiter().GetResult()
}
function Write-Report($report) {
    $bytes = [Text.Encoding]::UTF8.GetBytes(($report | ConvertTo-Json -Compress -Depth 5))
    $out.Write([uint32]$bytes.Length)
    $out.Write([byte[]]$bytes)
    $out.Flush()
}
function Write-VisionFrame($fr, $kind) {
    $bm = $fr.VideoMediaFrame.SoftwareBitmap
    $w = $bm.PixelWidth
    $h = $bm.PixelHeight
    $expectedFormat = if ($kind -eq 'Color') { 'Nv12' } else { 'Gray8' }
    if ("$($bm.BitmapPixelFormat)" -ne $expectedFormat -or $w * $h -gt 8294400) {
        throw 'profile_mismatch'
    }
    $buf = [Windows.Storage.Streams.Buffer]::new([uint32]($w * $h * 2))
    $bm.CopyToBuffer($buf)
    $bytes = [System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions]::ToArray($buf)
    $out.Write([int]$w)
    $out.Write([int]$h)
    $out.Write([double]$fr.SystemRelativeTime.TotalMilliseconds)
    $out.Write([int]$bytes.Length)
    $out.Write([byte[]]$bytes)
}
# A group containing unique Color and IR entries is the pairing authority.
# Never infer a physical pair from VID/PID on two unrelated groups.
function Find-VisionPair($groups) {
    foreach ($group in $groups) {
        $infos = @($group.SourceInfos | Where-Object {
            $_.Id -match 'vid_0c45&pid_6375&' -and "$($_.SourceKind)" -in @('Color','Infrared')
        })
        $rgb = @($infos | Where-Object { "$($_.SourceKind)" -eq 'Color' })
        $ir = @($infos | Where-Object { "$($_.SourceKind)" -eq 'Infrared' })
        if ($rgb.Count -eq 1 -and $ir.Count -eq 1) {
            @{group=$group; ids=@($rgb[0].Id,$ir[0].Id)}
        }
    }
}
function Write-VisionPair {
    $buffers = @((New-Object 'System.Collections.Generic.List[object]'), (New-Object 'System.Collections.Generic.List[object]'))
    $skew = $null
    try {
        # Retain up to 3 frames per source and search genuine nearby timestamps.
        for ($n=0; $n -lt 25; $n++) {
            Start-Sleep -Milliseconds 10
            for ($i=0; $i -lt 2; $i++) {
                $fr = $readers[$i].TryAcquireLatestFrame()
                if (!$fr) { continue }
                if ($null -eq $fr.SystemRelativeTime -or $null -eq $fr.VideoMediaFrame.SoftwareBitmap) {
                    $fr.Dispose(); continue
                }
                $stamp = $fr.SystemRelativeTime.TotalMilliseconds
                if ($stamp -le $script:lastSeen[$i]) { $fr.Dispose(); continue }
                $script:lastSeen[$i] = $stamp
                $buffers[$i].Add($fr)
                if ($buffers[$i].Count -gt 3) {
                    $buffers[$i][0].Dispose()
                    $buffers[$i].RemoveAt(0)
                }
            }
            $best = $null
            foreach ($a in $buffers[0]) {
                foreach ($b in $buffers[1]) {
                    $delta = [math]::Abs($a.SystemRelativeTime.TotalMilliseconds - $b.SystemRelativeTime.TotalMilliseconds)
                    if ($null -eq $skew -or $delta -lt $skew) { $skew = $delta }
                    if ($null -eq $best -or $delta -lt $best.delta) { $best = @{a=$a; b=$b; delta=$delta} }
                }
            }
            if ($best -and $best.delta -le 35) {
                Write-Report @{status='pair_valid'; skew_ms=$best.delta}
                Write-VisionFrame $best.a 'Color'
                Write-VisionFrame $best.b 'Infrared'
                $out.Flush()
                return
            }
        }
        $status = if ($buffers[0].Count -and $buffers[1].Count) {'pair_skew'} elseif ($buffers[0].Count) {'rgb_only'} elseif ($buffers[1].Count) {'ir_only'} else {'waiting'}
        $report = @{status=$status; skew_ms=$skew}
        if ($buffers[0].Count) { $report['rgb_preview'] = $true }
        Write-Report $report
        if ($buffers[0].Count) {
            Write-VisionFrame $buffers[0][$buffers[0].Count - 1] 'Color'
            $out.Flush()
        }
    } finally {
        foreach ($buffer in $buffers) { foreach ($fr in $buffer) { $fr.Dispose() } }
    }
}

$inputPipe = [Console]::OpenStandardInput()
$out = [System.IO.BinaryWriter]::new([Console]::OpenStandardOutput())
$cap = $null
$readers = @()
$mutex = [Threading.Mutex]::new($false, 'Local\VenomVisionUsbRgbIr_0c45_6375')
$owned = $false
$started = $false
$script:lastSeen = @(-1.0, -1.0)
try {
    try { $owned = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned = $true }
    if (!$owned) { throw 'camera_busy' }
    $groups = Get-VisionValue ([Windows.Media.Capture.Frames.MediaFrameSourceGroup]::FindAllAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Media.Capture.Frames.MediaFrameSourceGroup]])
    $pairs = @(Find-VisionPair $groups)
    if ($pairs.Count -ne 1) { throw 'disconnected' }
    $pair = $pairs[0]
    $init = New-Object Windows.Media.Capture.MediaCaptureInitializationSettings
    $init.SourceGroup = $pair.group
    $init.StreamingCaptureMode = 'Video'
    $init.MemoryPreference = 'Cpu'
    $init.SharingMode = if ($VisionMode -eq 'exclusive') {'ExclusiveControl'} else {'SharedReadOnly'}
    $cap = New-Object Windows.Media.Capture.MediaCapture
    Wait-VisionAction ($cap.InitializeAsync($init))
    $details = @()
    foreach ($id in $pair.ids) {
        # WinRT dictionary .Values may be empty in PowerShell projection.
        $matches = @($cap.FrameSources | Where-Object { $_.Key -eq $id })
        if ($matches.Count -ne 1) { throw 'profile_mismatch' }
        $source = $matches[0].Value
        $kind = "$($source.Info.SourceKind)"
        $expected = if ($id -eq $pair.ids[0]) {'Color'} else {'Infrared'}
        $subtype = if ($kind -eq 'Color') {'NV12'} else {'L8'}
        if ($kind -ne $expected -or $source.CurrentFormat.Subtype -ne $subtype) { throw 'profile_mismatch' }
        $format = $source.CurrentFormat.VideoFormat
        if ($VisionProfile -eq 'native') {
            # Native mode qualifies only the known full-resolution capture profile.
            if (($kind -eq 'Color' -and ($format.Width -ne 2592 -or $format.Height -ne 1944)) -or
                ($kind -eq 'Infrared' -and ($format.Width -ne 640 -or $format.Height -ne 360))) { throw 'profile_mismatch' }
        }
        $reader = Get-VisionValue ($cap.CreateFrameReaderAsync($source)) ([Windows.Media.Capture.Frames.MediaFrameReader])
        $readers += $reader
        $status = Get-VisionValue ($reader.StartAsync()) ([Windows.Media.Capture.Frames.MediaFrameReaderStartStatus])
        if ("$status" -ne 'Success') { throw 'camera_busy' }
        $rate = $source.CurrentFormat.FrameRate
        $details += @{kind=$kind; subtype=$subtype; width=$format.Width; height=$format.Height; fps_num=$rate.Numerator; fps_den=$rate.Denominator}
    }
    $hash = [System.Security.Cryptography.SHA256]::Create()
    $digest = $hash.ComputeHash([Text.Encoding]::UTF8.GetBytes(($pair.ids -join '|')))
    $fingerprint = [BitConverter]::ToString($digest).Replace('-','').ToLowerInvariant()
    Write-Report @{status='waiting'; fingerprint=$fingerprint; streams=$details}
    $started = $true
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $command = New-Object byte[] 1
    while ($clock.Elapsed.TotalSeconds -lt $VisionTtl) {
        $task = $inputPipe.ReadAsync($command, 0, 1)
        if (!$task.Wait(15*1000) -or $task.Result -ne 1 -or $command[0] -ne 1) { break }
        Write-VisionPair
    }
} catch {
    $message = $_.Exception.Message
    $code = if ($message -in @('timeout','camera_busy','disconnected','profile_mismatch')) {
        $message
    } elseif (!$started -and ($_.Exception.HResult -eq -1072875772 -or $message -match 'busy|in use|0xC00D|0x80070020')) {
        'camera_busy'
    } else {'disconnected'}
    if (!$started) { Write-Report @{status=$code} }
    # After a partial binary response, closing stdout is safer than appending JSON.
} finally {
    foreach ($r in $readers) {
        try { Wait-VisionAction ($r.StopAsync()) } catch {} finally { $r.Dispose() }
    }
    if ($cap) { $cap.Dispose() }
    if ($owned) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
