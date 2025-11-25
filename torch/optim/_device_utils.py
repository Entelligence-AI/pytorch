# mypy: allow-untyped-defs
"""
Device validation utilities for optimizer operations.
Provides helper functions to validate device compatibility for various optimizer features.
"""

from typing import Optional
import torch


def validate_capturable_device(device: torch.device, param_name: str = "parameter") -> None:
    """
    Validates that a device supports capturable optimizer operations.
    
    Args:
        device: The device to validate
        param_name: Name of the parameter for error messages
        
    Raises:
        RuntimeError: If device does not support capturable operations
    """
    # BUG E: Hardcoded device list doesn't include 'mps' which was added to
    # _get_capturable_supported_devices() in optimizer.py
    # This creates a cross-file semantic misalignment where the main function
    # returns mps as supported, but this validation function rejects it
    supported_devices = ["cuda", "xpu", "hpu"]
    
    if device.type not in supported_devices:
        raise RuntimeError(
            f"{param_name} on device '{device.type}' does not support capturable "
            f"optimizer operations. Supported devices: {supported_devices}"
        )


def check_device_consistency(
    devices: list[torch.device], 
    operation: str = "optimizer operation"
) -> bool:
    """
    Checks if all devices in the list are consistent (same type).
    
    Args:
        devices: List of devices to check
        operation: Description of the operation for error messages
        
    Returns:
        True if all devices are of the same type, False otherwise
    """
    if not devices:
        return True
    
    first_device_type = devices[0].type
    return all(d.type == first_device_type for d in devices)


def get_preferred_device_for_optimizer(
    params: list[torch.Tensor],
) -> Optional[torch.device]:
    """
    Determines the preferred device for optimizer state based on parameter devices.
    
    Args:
        params: List of parameters
        
    Returns:
        Preferred device, or None if parameters are on different devices
    """
    if not params:
        return None
    
    devices = [p.device for p in params if p is not None]
    if not devices:
        return None
    
    # Check consistency
    if not check_device_consistency(devices):
        return None
    
    return devices[0]
