import * as React from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { fetchCvatDevStatus } from '@/api/cvat';
import { fetchUploadOptions, uploadVideo } from '@/api/videos';
import { Button } from '@/components/base/button';
import { Modal } from '@/components/base/popups';
import { TextField } from '@/components/base/controls';
import { PanelError } from '@/components/base/feedback';
import { useToast } from '@/components/base/toast';

import { clock, localDuration, refusal } from './upload-limits';

const ACCEPT =
  '.mp4,.mov,.avi,.mkv,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska';

export function UploadDialog({
  open,
  onOpenChange,
  onUploaded,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onUploaded: (videoId: string) => void;
}) {
  const toast = useToast();
  const queryClient = useQueryClient();
  const [file, setFile] = React.useState<File | null>(null);
  const [cameraId, setCameraId] = React.useState('');
  const [syncToCvat, setSyncToCvat] = React.useState(true);
  const [seconds, setSeconds] = React.useState<number | null>(null);
  const [sent, setSent] = React.useState(0);
  const options = useQuery({ queryKey: ['upload-options'], queryFn: fetchUploadOptions });
  const problem = file ? refusal(file, seconds, options.data) : null;
  const cvat = useQuery({ queryKey: ['cvat-dev-status'], queryFn: fetchCvatDevStatus });

  const upload = useMutation({
    mutationFn: () => uploadVideo(file as File, cameraId,
      Boolean(cvat.data?.enabled && cvat.data.configured && syncToCvat), setSent),
    onMutate: () => setSent(0),
    onSuccess: (video) => {
      void queryClient.invalidateQueries({ queryKey: ['videos'] });
      void queryClient.invalidateQueries({ queryKey: ['facets'] });
      toast.add({ title: `${video.original_filename} uploaded`, type: 'success' });
      setFile(null);
      setCameraId('');
      onOpenChange(false);
      onUploaded(video.id);
    },
  });

  // The measurement belongs to one file; a slow answer about an earlier choice is dropped.
  const latest = React.useRef<File | null>(null);
  const choose = (chosen: File | null) => {
    latest.current = chosen;
    setFile(chosen);
    setSeconds(null);
    upload.reset();
    if (chosen) {
      void localDuration(chosen).then((length) => {
        if (latest.current === chosen) setSeconds(length);
      });
    }
  };

  const longest = options.data?.max_duration_seconds;

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      narrow
      title="Upload an underwater video"
      description={
        'MP4, MOV, AVI or MKV' +
        (longest ? `, up to ${clock(longest)} long` : '') +
        '. Uploading stores the file; you choose when processing starts.'
      }
      footer={
        <>
          <Button variant="quiet" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!file || problem !== null || upload.isPending || cvat.isLoading}
            onClick={() => upload.mutate()}
          >
            {upload.isPending ? progressLabel(sent) : 'Upload'}
          </Button>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 'var(--space-4)' }}>
        <label style={{ display: 'grid', gap: 'var(--space-1)' }}>
          <span style={{ fontWeight: 'var(--weight-medium)', fontSize: 'var(--text-sm)' }}>
            Video file
          </span>
          <input
            type="file"
            accept={ACCEPT}
            disabled={upload.isPending}
            onChange={(event) => choose(event.target.files?.[0] ?? null)}
          />
        </label>

        {problem ? <PanelError title="This video cannot be uploaded" message={problem} /> : null}

        <TextField
          label="Camera ID"
          value={cameraId}
          onChange={setCameraId}
          maxLength={128}
          placeholder="e.g. River camera 2"
          description="Optional. Used to group and filter the library later."
        />

        {cvat.data?.enabled ? (
          <label style={{ display: 'grid', gap: 'var(--space-1)', fontSize: 'var(--text-sm)' }}>
            <span style={{ fontWeight: 'var(--weight-medium)' }}>Development: CVAT</span>
            <span>
              <input type="checkbox" checked={syncToCvat}
                disabled={!cvat.data.configured}
                onChange={(event) => setSyncToCvat(event.target.checked)} />{' '}
              Send this video to CVAT for human review
            </span>
            <span className="note">
              {cvat.data.configured
                ? 'The video uploads to CVAT after this upload. Detection tracks are added after processing.'
                : 'Set CVAT credentials in the server configuration to enable this.'}
            </span>
          </label>
        ) : null}

        {upload.isError ? (
          <PanelError
            title="Upload did not complete"
            message={upload.error instanceof Error ? upload.error.message : 'Upload failed'}
            onRetry={() => upload.mutate()}
          />
        ) : null}
      </div>
    </Modal>
  );
}

/** Once every byte is sent, the server is still checking the file. */
function progressLabel(sent: number): string {
  if (sent <= 0) return 'Uploading…';
  return sent >= 1 ? 'Checking…' : `Uploading ${Math.floor(sent * 100)}%`;
}
