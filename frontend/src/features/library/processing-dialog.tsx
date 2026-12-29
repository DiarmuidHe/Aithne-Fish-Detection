import * as React from 'react';
import { useQuery } from '@tanstack/react-query';

import { fetchDetectionModels } from '@/api/system';
import { Button } from '@/components/base/button';
import { PanelError } from '@/components/base/feedback';
import { Modal } from '@/components/base/popups';
import { SingleSelect } from '@/components/base/select';

export function ProcessingDialog({
  open,
  onOpenChange,
  onProcess,
  title,
  replacesTracks,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onProcess: (modelId: string) => void;
  title: string;
  replacesTracks: boolean;
}) {
  const [modelId, setModelId] = React.useState<string>();
  const models = useQuery({ queryKey: ['detection-models'], queryFn: fetchDetectionModels, enabled: open });
  const selected = models.data?.find((model) => model.id === modelId && model.available)
    ?? models.data?.find((model) => model.available);
  const options = (models.data ?? []).map((model) => ({
    value: model.id,
    label: model.available ? model.label : `${model.label}, unavailable`,
    disabled: !model.available,
  }));
  const unavailableReasons = [...new Set(models.data?.flatMap(
    (model) => model.unavailable_reason ? [model.unavailable_reason] : [],
  ))];

  function changeOpen(next: boolean) {
    if (!next) setModelId(undefined);
    onOpenChange(next);
  }

  return (
    <Modal
      open={open}
      onOpenChange={changeOpen}
      narrow
      title={title}
      description={replacesTracks ? 'Processing again replaces existing tracks and review decisions.' : undefined}
      footer={
        <>
          <Button variant="quiet" onClick={() => changeOpen(false)}>Cancel</Button>
          <Button
            variant="primary"
            disabled={!selected || models.isError}
            onClick={() => {
              if (!selected) return;
              changeOpen(false);
              onProcess(selected.id);
            }}
          >
            Queue processing
          </Button>
        </>
      }
    >
      {models.isLoading ? <p role="status">Loading detection models…</p> : null}
      {models.isError ? (
        <PanelError
          title="Detection models did not load"
          message={models.error.message}
          onRetry={() => void models.refetch()}
        />
      ) : null}
      {models.data ? (
        <>
          <SingleSelect
            label="Detection model"
            options={options}
            value={selected?.id ?? ''}
            onChange={setModelId}
          />
          {selected ? <p>{selected.description}</p> : <p>No detection models are currently available.</p>}
          {unavailableReasons.length > 0 ? <p className="note">{unavailableReasons.join(' ')}</p> : null}
        </>
      ) : null}
    </Modal>
  );
}
