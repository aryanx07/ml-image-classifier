variable "region" {
  description = "AWS region"
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Prefix used for resource names"
  type        = string
  default     = "ml-image-classifier"
}

variable "instance_type" {
  description = "EC2 instance type (PyTorch needs about 2 GB RAM)"
  type        = string
  default     = "t3.small"
}

variable "repo_url" {
  description = "Public GitHub repository that contains the Dockerfile"
  type        = string
  default     = "https://github.com/aryanx07/ml-image-classifier.git"
}

variable "ssh_cidr" {
  description = "IP range allowed to SSH. Use your own IP, for example 203.0.113.5/32"
  type        = string
  default     = "0.0.0.0/0"
}
