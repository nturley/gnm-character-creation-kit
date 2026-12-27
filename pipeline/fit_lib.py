import os,pickle,sys,time,dataclasses,numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as C,first_order_fitter,forward,parameters as P
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box,gmr as gp,intrinsics,landmark_weights as lw,landmarks as lp,pipeline,pnp_initializer,image_io
from gnm.prediction.fitter.scenarios import collection_builder as cb,presets,scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr,landmarks
from gnm.prediction.predictors.backends import tflite
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax,gnm_numpy as g
S=g.GNMRemoteSource.HUGGING_FACE;V=g.GNMMajorVersion.V4;H=g.GNMVariant.HEAD
gnm_np=gnm_loader.load_gnm_from_remote(g.GNM,version=V,variant=H,source=S)
# without a thread count the big models run on one core; one thread per real core is about the best a CPU does
THREADS=tflite.TFLiteOptions(num_threads=int(os.environ.get('KIT_THREADS') or max(1,(os.cpu_count() or 2)//2)))
def run(ps,o,p):
  for q in ps:
    t=time.time();o,p=q.process(o,p);print(type(q).__name__,round(time.time()-t,1),flush=True)
  return o,p
def pre1(names,out):
  L=landmarks.LandmarkModel.from_remote(version=V,variant=H,preset=catalog.LandmarkModelPreset.VIT_LARGE,source=S,backend_options=THREADS)
  sc=scenario.Scenario.SINGLE_PERSON_IMAGES
  b=cb.CollectionBuilder.from_scenario(sc,gnm_np=gnm_np,image_processor=image_io.ImageProcessor.from_images([f'fr/{n}.png' for n in names]))
  o,p=run((b.processors[0],box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=L)),lp.DenseLandmarksProcessor(model=L,refinement_steps=0),*b.processors[1:],lw.OutOfFrameWeightsProcessor()),C.Collection(),P.FittingParameters())
  pickle.dump((o,p),open(out,'wb'))
def pre2(inp,out,focal=1.0):
  o,p=pickle.load(open(inp,'rb'))
  G=gmr.GMRModel.from_remote(version=V,variant=H,preset=catalog.GMRModelPreset.VIT_LARGE,signature='inference_with_camera_to_image',source=S,backend_options=THREADS)
  o,p=run((intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=focal),gp.GMRProcessor(model=G,gnm_np=gnm_np),pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np)),o,p)
  pickle.dump((o,p),open(out,'wb'))
def fit(o,p,steps=2000,**kw):
  J=gnm_jax.GNM.from_gnm(gnm_np);st=tuple(dataclasses.replace(s,num_steps=steps,learning_rate=presets.warmup_cosine_schedule(steps)) for s in presets.same_person_preset())
  f=first_order_fitter.FirstOrderFitter(stages=st,forward_fn=lambda parameters,collection:forward.landmark_fitting_forward(gnm_jnp=J,parameters=parameters,collection=collection),losses=face_losses.build_face_loss(gnm_np=gnm_np,**kw),verbose=False)
  return f.process(o,p)
