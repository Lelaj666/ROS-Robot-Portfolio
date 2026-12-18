# Source this file in the shell used to run Isaac Sim / Isaac Lab.
export VK_DRIVER_FILES=/workspace/nvidia_egl_vulkan_icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
if [ -f /workspace/.runtime/robonaldo-graphics/driver/usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export LD_LIBRARY_PATH="/workspace/.runtime/robonaldo-graphics/driver/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export VK_DRIVER_FILES=/workspace/.runtime/robonaldo-graphics/nvidia-egl-vulkan.json
    export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
fi
export OMNI_KIT_ALLOW_ROOT=1
export XDG_RUNTIME_DIR=/tmp/robonaldo-runtime
install -d -m 700 "$XDG_RUNTIME_DIR"
